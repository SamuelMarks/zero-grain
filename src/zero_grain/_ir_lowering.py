"""Pure IR lowering of Grain pipelines into FrozenLogicalGraph and ProvenGraph[AcyclicAndSchemaPhase]."""

from __future__ import annotations

from ml_switcheroo_ir import (
    ACYCLIC_CANONICAL_OPTIMIZE_PIPELINE,
    FROZEN_LOGICAL_GRAPH_EQ,
    FROZEN_LOGICAL_GRAPH_HASH,
    GRAIN_REGISTRY,
    LOGICAL_GRAPH_PRETTY,
    AcyclicAndSchemaPhase,
    AcyclicSortedPhase,
    AttributeValue,
    Err,
    FrozenLogicalGraph,
    GraphCycleDiagnosticError,
    Invalid,
    LogicalEdge,
    LogicalGraph,
    LogicalNode,
    NodeId,
    Ok,
    OpName,
    ProvenGraph,
    Result,
    SchemaValidationBatchError,
    freeze_graph,
    prove_acyclic_sorted,
    thaw_graph,
    upgrade_to_schema_valid,
)

from zero_grain._errors import GrainDomainError, IrUpstreamGrainFault
from zero_grain._stages import (
    DatasetStage,
    MixStage,
    OpsStage,
    RepeatStage,
    ShuffleStage,
    SliceStage,
    SourceStage,
)
from zero_grain._types import ElementTree
from zero_grain.data_loader import DataLoader
from zero_grain.dataset import IterDataset, MapDataset
from zero_grain.operations import BatchOperation

OP_MAP_DATASET: OpName = OpName("MapDataset")
OP_ITER_DATASET: OpName = OpName("IterDataset")
OP_DATA_LOADER: OpName = OpName("DataLoader")
OP_BATCH: OpName = OpName("batch")
OP_MAP: OpName = OpName("map")


class _LoweringState:
    """Mutable builder state localized strictly inside ``lower_dataset_to_logical_graph``.

    Attributes:
        nodes (dict[str, LogicalNode]): Ordered node table keyed by ``NodeId`` string.
        edges (list[LogicalEdge]): Directed data-flow edges.
        inputs (list[str]): Graph input node identifiers.
        counter (int): Monotonically increasing node index counter.
    """

    def __init__(self) -> None:
        """Initialize an empty ``_LoweringState``."""
        self.nodes: dict[str, LogicalNode] = {}
        self.edges: list[LogicalEdge] = []
        self.inputs: list[str] = []
        self.counter: int = 0

    def next_id(self, prefix: str) -> NodeId:
        """Allocate a fresh ``NodeId`` for ``prefix``.

        Args:
            prefix (str): Descriptive identifier prefix without whitespace.

        Returns:
            NodeId: Fresh deterministic ``NodeId``.
        """
        raw = f"{prefix}_{self.counter}"
        self.counter += 1
        return NodeId(raw)

    def add_input_node(self, prefix: str) -> NodeId:
        """Emit an ``Input`` source node and register it in ``self.inputs``.

        Args:
            prefix (str): Descriptive input prefix (e.g. ``"data_source"``, ``"sampler"``, ``"transform"``).

        Returns:
            NodeId: ``NodeId`` of the newly created input node.
        """
        nid = self.next_id(prefix)
        self.nodes[str(nid)] = LogicalNode(
            id=str(nid),
            op_type="Input",
            domain="ai.onnx",
            inputs=[],
            outputs=[f"{nid}_out"],
        )
        self.inputs.append(str(nid))
        return nid

    def add_grain_node(
        self,
        op_name: OpName,
        upstream_ids: tuple[NodeId, ...],
        attributes: dict[str, AttributeValue] | None = None,
    ) -> NodeId:
        """Append a ``grain``-domain ``LogicalNode`` matching ``GRAIN_REGISTRY``.

        Args:
            op_name (OpName): Grain operator name registered in ``GRAIN_REGISTRY``.
            upstream_ids (tuple[NodeId, ...]): Ordered upstream producer node IDs.
            attributes (dict[str, AttributeValue] | None): Optional operator attributes.

        Returns:
            NodeId: ``NodeId`` of the emitted node.
        """
        nid = self.next_id(f"grain_{op_name}")
        node_inputs = [f"{uid}_out" for uid in upstream_ids]
        self.nodes[str(nid)] = LogicalNode(
            id=str(nid),
            op_type=str(op_name),
            domain="grain",
            inputs=node_inputs,
            outputs=[f"{nid}_out"],
            attributes=dict(attributes) if attributes is not None else {},
        )
        for arg_idx, uid in enumerate(upstream_ids):
            self.edges.append(
                LogicalEdge(
                    source=str(uid),
                    target=str(nid),
                    source_idx=0,
                    target_idx=arg_idx,
                    value_name=f"{uid}_out",
                )
            )
        return nid


def _lower_stage_into(
    stage: DatasetStage,
    state: _LoweringState,
) -> NodeId:
    """Recursively lower a ``DatasetStage`` sum-type node into ``state``.

    Args:
        stage (DatasetStage): Dataset stage ADT node to lower.
        state (_LoweringState): Localized graph builder state.

    Returns:
        NodeId: ``NodeId`` representing the stage output.
    """
    match stage:
        case SourceStage():
            src_id = state.add_input_node("data_source")
            return state.add_grain_node(OP_MAP_DATASET, (src_id,))

        case SliceStage(parent=parent) | RepeatStage(parent=parent) | ShuffleStage(parent=parent):
            p_id = _lower_stage_into(parent, state)
            return state.add_grain_node(OP_MAP_DATASET, (p_id,))

        case MixStage(parents=parents):
            if not parents:
                empty_src = state.add_input_node("empty_mix_source")
                return state.add_grain_node(OP_MAP_DATASET, (empty_src,))
            acc_id = _lower_stage_into(parents[0], state)
            for extra_parent in parents[1:]:
                extra_id = _lower_stage_into(extra_parent, state)
                acc_id = state.add_grain_node(OP_MAP, (acc_id, extra_id))
            return acc_id

        case OpsStage(parent=parent, local_ops=local_ops):
            curr_id = _lower_stage_into(parent, state)
            if not local_ops:
                return state.add_grain_node(OP_MAP_DATASET, (curr_id,))
            for op in local_ops:
                if isinstance(op, BatchOperation):
                    curr_id = state.add_grain_node(
                        OP_BATCH,
                        (curr_id,),
                        attributes={
                            "batch_size": op.batch_size,
                            "drop_remainder": op.drop_remainder,
                        },
                    )
                else:
                    tf_id = state.add_input_node("transform")
                    curr_id = state.add_grain_node(OP_MAP, (curr_id, tf_id))
            return curr_id

        case batch_stage:
            if batch_stage.parent is None:
                base_id = state.add_input_node("batch_source")
            else:
                base_id = _lower_stage_into(batch_stage.parent, state)
            return state.add_grain_node(
                OP_BATCH,
                (base_id,),
                attributes={
                    "batch_size": int(batch_stage.batch_size),
                    "drop_remainder": batch_stage.drop_remainder,
                },
            )


def lower_dataset_to_logical_graph(
    pipeline: MapDataset[ElementTree] | IterDataset[ElementTree] | DataLoader[ElementTree],
) -> LogicalGraph:
    """Totality-preserving lowering of ``pipeline`` into a ``grain``-domain ``LogicalGraph``.

    Args:
        pipeline (MapDataset[ElementTree] | IterDataset[ElementTree] | DataLoader[ElementTree]):
            High-level Grain dataset or data loader pipeline.

    Returns:
        LogicalGraph: Lowered ``grain``-domain ``LogicalGraph``.
    """
    _ = tuple(GRAIN_REGISTRY.keys())
    state = _LoweringState()

    if isinstance(pipeline, MapDataset):
        term_id = _lower_stage_into(pipeline.stage, state)
    elif isinstance(pipeline, IterDataset):
        map_id = _lower_stage_into(pipeline.dataset.stage, state)
        term_id = state.add_grain_node(OP_ITER_DATASET, (map_id,))
    else:
        ds_in = state.add_input_node("data_source")
        smp_in = state.add_input_node("sampler")
        ops_in = state.add_input_node("operations")
        curr_id = state.add_grain_node(
            OP_DATA_LOADER,
            (ds_in, smp_in, ops_in),
            attributes={
                "worker_count": pipeline.worker_count,
                "worker_buffer_size": pipeline.worker_buffer_size,
            },
        )
        for op in pipeline.operations:
            if isinstance(op, BatchOperation):
                curr_id = state.add_grain_node(
                    OP_BATCH,
                    (curr_id,),
                    attributes={
                        "batch_size": op.batch_size,
                        "drop_remainder": op.drop_remainder,
                    },
                )
            else:
                tf_in = state.add_input_node("transform")
                curr_id = state.add_grain_node(OP_MAP, (curr_id, tf_in))
        term_id = curr_id

    return LogicalGraph(
        name="zero_grain_pipeline",
        nodes=state.nodes,
        edges=state.edges,
        inputs=state.inputs,
        outputs=[str(term_id)],
    )


def lower_dataset_to_ir(
    pipeline: MapDataset[ElementTree] | IterDataset[ElementTree] | DataLoader[ElementTree],
) -> Result[GrainDomainError, FrozenLogicalGraph]:
    """Lower ``pipeline`` into an immutable ``FrozenLogicalGraph`` value.

    Args:
        pipeline (MapDataset[ElementTree] | IterDataset[ElementTree] | DataLoader[ElementTree]):
            Grain dataset or data loader pipeline.

    Returns:
        Result[GrainDomainError, FrozenLogicalGraph]: ``Ok(FrozenLogicalGraph)``.
    """
    return Ok(freeze_graph(lower_dataset_to_logical_graph(pipeline)))


def prove_logical_graph_pipeline(
    graph: LogicalGraph,
) -> Result[GrainDomainError, ProvenGraph[AcyclicAndSchemaPhase]]:
    """Verify DAG acyclicity, optimize via ``ACYCLIC_CANONICAL_OPTIMIZE_PIPELINE``, and prove schema validity.

    Args:
        graph (LogicalGraph): Candidate ``LogicalGraph`` to certify.

    Returns:
        Result[GrainDomainError, ProvenGraph[AcyclicAndSchemaPhase]]:
            Cumulative covariant proof witness ``Ok(ProvenGraph[AcyclicAndSchemaPhase])`` or ``Err``.
    """
    acyclic_res = prove_acyclic_sorted(graph)
    if isinstance(acyclic_res, Err):
        cycle_ids = tuple(NodeId(nid) for nid in graph.nodes)
        return Err(
            IrUpstreamGrainFault(
                GraphCycleDiagnosticError(
                    cycle_nodes=cycle_ids,
                    message=str(acyclic_res.error),
                )
            )
        )
    optimized: ProvenGraph[AcyclicSortedPhase] = ACYCLIC_CANONICAL_OPTIMIZE_PIPELINE.apply_acyclic(acyclic_res.value)
    schema_val = upgrade_to_schema_valid(optimized)
    if isinstance(schema_val, Invalid):
        return Err(IrUpstreamGrainFault(SchemaValidationBatchError(diagnostics=schema_val.errors)))
    return Ok(schema_val.value)


def prove_dataset_pipeline(
    pipeline: MapDataset[ElementTree] | IterDataset[ElementTree] | DataLoader[ElementTree],
) -> Result[GrainDomainError, ProvenGraph[AcyclicAndSchemaPhase]]:
    """Lower ``pipeline`` and certify it to ``ProvenGraph[AcyclicAndSchemaPhase]`` against ``GRAIN_REGISTRY``.

    Args:
        pipeline (MapDataset[ElementTree] | IterDataset[ElementTree] | DataLoader[ElementTree]):
            Grain dataset or data loader pipeline.

    Returns:
        Result[GrainDomainError, ProvenGraph[AcyclicAndSchemaPhase]]:
            ``Ok(ProvenGraph[AcyclicAndSchemaPhase])`` or ``Err(GrainDomainError)``.
    """
    return prove_logical_graph_pipeline(lower_dataset_to_logical_graph(pipeline))


def render_frozen_pipeline_graph(frozen: FrozenLogicalGraph) -> tuple[str, int]:
    """Render ``frozen`` via ``LOGICAL_GRAPH_PRETTY`` and compute its ``FROZEN_LOGICAL_GRAPH_HASH``.

    Args:
        frozen (FrozenLogicalGraph): Immutable lowered pipeline graph.

    Returns:
        tuple[str, int]: ``(pretty_rendered_graph, structural_hash)``.
    """
    pretty_text = LOGICAL_GRAPH_PRETTY.render(thaw_graph(frozen))
    hash_int = FROZEN_LOGICAL_GRAPH_HASH.hash_value(frozen)
    return pretty_text, hash_int


def frozen_pipeline_graphs_equal(lhs: FrozenLogicalGraph, rhs: FrozenLogicalGraph) -> bool:
    """Compare two ``FrozenLogicalGraph`` pipelines structurally using ``FROZEN_LOGICAL_GRAPH_EQ``.

    Args:
        lhs (FrozenLogicalGraph): First frozen pipeline graph.
        rhs (FrozenLogicalGraph): Second frozen pipeline graph.

    Returns:
        bool: True when both frozen graphs are structurally equal.
    """
    return FROZEN_LOGICAL_GRAPH_EQ.eq(lhs, rhs)


__all__ = [
    "OP_BATCH",
    "OP_DATA_LOADER",
    "OP_ITER_DATASET",
    "OP_MAP",
    "OP_MAP_DATASET",
    "frozen_pipeline_graphs_equal",
    "lower_dataset_to_ir",
    "lower_dataset_to_logical_graph",
    "prove_dataset_pipeline",
    "prove_logical_graph_pipeline",
    "render_frozen_pipeline_graph",
]
