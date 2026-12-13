#!/usr/bin/env bash
set -euo pipefail

export UV_DYNAMIC_VERSIONING_BYPASS="2.2.0"
export PDM_BUILD_SCM_VERSION="2.2.0"

REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"

_is_ready_venv() {
  local venv_dir="$1"
  [ -x "$venv_dir/bin/python3" ] || return 1
  if [ -f "$venv_dir/.ready_v0216" ]; then
    [ -x "$venv_dir/bin/ruff" ] || command -v ruff >/dev/null 2>&1 || return 1
    return 0
  fi
  "$venv_dir/bin/python3" -c '
import sys
if sys.version_info < (3, 10):
    raise SystemExit(1)
import absl, cdd, griffe, interrogate, ml_ecosystem_snapshots, ml_switcheroo_compiler, ml_switcheroo_ir, mypy, numpy, parameterized, pydantic, pytest, pytest_cov
' >/dev/null 2>&1 || return 1
  [ -x "$venv_dir/bin/ruff" ] || command -v ruff >/dev/null 2>&1 || return 1
  touch "$venv_dir/.ready_v0216" 2>/dev/null || true
  return 0
}

_bootstrap_cache_venv() {
  local cache_venv="$1"
  local uv_bin=""
  if [ -x "$HOME/.local/bin/uv" ]; then
    uv_bin="$HOME/.local/bin/uv"
  elif command -v uv >/dev/null 2>&1; then
    uv_bin="$(command -v uv)"
  fi

  if [ -n "$uv_bin" ]; then
    "$uv_bin" venv --seed --python 3.12 --clear "$cache_venv" >/dev/null
    "$uv_bin" pip install --python "$cache_venv/bin/python" --quiet \
      "pytest>=7.0" "pytest-cov>=4.0" ruff mypy interrogate build \
      hatchling hatch-requirements-txt editables \
      absl-py parameterized numpy "pydantic>=2.0" colorama typing-extensions
    "$uv_bin" pip install --python "$cache_venv/bin/python" --quiet \
      "cdd @ https://github.com/offscale/cdd-python/releases/download/v0.0.99rc46/cdd-0.0.99rc46-py3-none-any.whl"
    if [ -d "$REPO_ROOT/../griffe/packages/griffelib" ]; then
      "$uv_bin" pip install --python "$cache_venv/bin/python" --quiet --no-deps \
        -e "$REPO_ROOT/../griffe/packages/griffelib" \
        -e "$REPO_ROOT/../griffe/packages/griffecli" \
        -e "$REPO_ROOT/../griffe"
    else
      "$cache_venv/bin/pip" install --quiet --ignore-requires-python --no-deps \
        "griffelib @ git+https://github.com/SamuelMarks/griffe.git@rest#subdirectory=packages/griffelib" \
        "griffecli @ git+https://github.com/SamuelMarks/griffe.git@rest#subdirectory=packages/griffecli" \
        "griffe @ git+https://github.com/SamuelMarks/griffe.git@rest"
    fi
    "$uv_bin" pip install --python "$cache_venv/bin/python" --quiet \
      "ml-switcheroo-ir @ https://github.com/SamuelMarks/ml-switcheroo-ir/releases/download/v0.0.9/ml_switcheroo_ir-0.0.9-py3-none-any.whl" \
      "ml-switcheroo-compiler @ https://github.com/SamuelMarks/ml-switcheroo-compiler/releases/download/v0.0.4/ml_switcheroo_compiler-0.0.4-py3-none-any.whl"
    "$uv_bin" pip install --python "$cache_venv/bin/python" --quiet --no-deps \
      "ml-ecosystem-snapshots @ https://github.com/SamuelMarks/ml-ecosystem-snapshots/releases/download/v0.0.9/ml_ecosystem_snapshots-0.0.9-py3-none-any.whl"
    for repo in zero-jax zero-chex zero-flax zero-optax zero-orbax; do
      if [ -d "$REPO_ROOT/../$repo" ]; then
        "$cache_venv/bin/pip" install --quiet --no-build-isolation --no-deps -e "$REPO_ROOT/../$repo"
      fi
    done
    "$cache_venv/bin/pip" install --quiet --no-build-isolation --no-deps -e "$REPO_ROOT"
  else
    local py_bin=""
    for cand in python3.12 python3.11 python3.10 /opt/homebrew/bin/python3 python3; do
      if command -v "$cand" >/dev/null 2>&1 && "$cand" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1; then
        py_bin="$(command -v "$cand")"
        break
      fi
    done
    if [ -z "$py_bin" ]; then
      echo "Error: Python >= 3.10 is required to run zero-grain hooks." >&2
      exit 1
    fi
    "$py_bin" -m venv "$cache_venv"
    "$cache_venv/bin/pip" install --quiet --upgrade pip
    "$cache_venv/bin/pip" install --quiet \
      "pytest>=7.0" "pytest-cov>=4.0" ruff mypy interrogate build \
      hatchling hatch-requirements-txt editables \
      absl-py parameterized numpy "pydantic>=2.0" colorama typing-extensions \
      "cdd @ https://github.com/offscale/cdd-python/releases/download/v0.0.99rc46/cdd-0.0.99rc46-py3-none-any.whl"
    "$cache_venv/bin/pip" install --quiet --ignore-requires-python --no-deps \
      "griffelib @ git+https://github.com/SamuelMarks/griffe.git@rest#subdirectory=packages/griffelib" \
      "griffecli @ git+https://github.com/SamuelMarks/griffe.git@rest#subdirectory=packages/griffecli" \
      "griffe @ git+https://github.com/SamuelMarks/griffe.git@rest"
    "$cache_venv/bin/pip" install --quiet \
      "ml-switcheroo-ir @ https://github.com/SamuelMarks/ml-switcheroo-ir/releases/download/v0.0.9/ml_switcheroo_ir-0.0.9-py3-none-any.whl" \
      "ml-switcheroo-compiler @ https://github.com/SamuelMarks/ml-switcheroo-compiler/releases/download/v0.0.4/ml_switcheroo_compiler-0.0.4-py3-none-any.whl"
    "$cache_venv/bin/pip" install --quiet --no-deps \
      "ml-ecosystem-snapshots @ https://github.com/SamuelMarks/ml-ecosystem-snapshots/releases/download/v0.0.9/ml_ecosystem_snapshots-0.0.9-py3-none-any.whl"
    for repo in zero-jax zero-chex zero-flax zero-optax zero-orbax; do
      if [ -d "$REPO_ROOT/../$repo" ]; then
        "$cache_venv/bin/pip" install --quiet --no-build-isolation --no-deps -e "$REPO_ROOT/../$repo"
      fi
    done
    "$cache_venv/bin/pip" install --quiet --no-build-isolation --no-deps -e "$REPO_ROOT"
  fi
}

if [ "${1:-}" = "--exec" ]; then
  shift
  ACTIVE_VENV=""
  if _is_ready_venv "$REPO_ROOT/.venv"; then
    ACTIVE_VENV="$REPO_ROOT/.venv"
  elif _is_ready_venv "$REPO_ROOT/../zero-jax/.venv"; then
    ACTIVE_VENV="$REPO_ROOT/../zero-jax/.venv"
  else
    CACHE_BASE="${PRE_COMMIT_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/pre-commit}"
    mkdir -p "$CACHE_BASE"
    CACHE_VENV="$CACHE_BASE/zero-grain-py312"
    LOCK_DIR="$CACHE_BASE/.zero-grain-py312.lock"
    if ! _is_ready_venv "$CACHE_VENV"; then
      while ! mkdir "$LOCK_DIR" 2>/dev/null; do
        sleep 1
      done
      trap 'rmdir "$LOCK_DIR" 2>/dev/null || true' EXIT
      if ! _is_ready_venv "$CACHE_VENV"; then
        _bootstrap_cache_venv "$CACHE_VENV"
      fi
      rmdir "$LOCK_DIR" 2>/dev/null || true
      trap - EXIT
    fi
    ACTIVE_VENV="$CACHE_VENV"
  fi

  export PATH="$ACTIVE_VENV/bin:/opt/homebrew/bin:$HOME/.local/bin:$PATH"
  export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/src:$REPO_ROOT/../zero-orbax/src:$REPO_ROOT/../zero-chex/src:$REPO_ROOT/../zero-jax/src:$REPO_ROOT/../zero-flax/src:$REPO_ROOT/../zero-optax/src${PYTHONPATH:+:$PYTHONPATH}"
  exec "$@"
fi

echo "Setting up local editable environment..."
pip uninstall -y ml-switcheroo >/dev/null 2>&1 || true
pip install \
  "pytest>=7.0" "pytest-cov>=4.0" ruff mypy interrogate build \
  hatchling hatch-requirements-txt editables \
  absl-py parameterized numpy "pydantic>=2.0" colorama typing-extensions
pip install "cdd @ https://github.com/offscale/cdd-python/releases/download/v0.0.99rc46/cdd-0.0.99rc46-py3-none-any.whl" || pip install --no-deps -e ../cdd-python
if [ -d "../griffe/packages/griffelib" ]; then
  pip install --no-deps -e ../griffe/packages/griffelib -e ../griffe/packages/griffecli -e ../griffe
else
  pip install --ignore-requires-python --no-deps \
    "griffelib @ git+https://github.com/SamuelMarks/griffe.git@rest#subdirectory=packages/griffelib" \
    "griffecli @ git+https://github.com/SamuelMarks/griffe.git@rest#subdirectory=packages/griffecli" \
    "griffe @ git+https://github.com/SamuelMarks/griffe.git@rest"
fi
pip install "ml-switcheroo-ir @ https://github.com/SamuelMarks/ml-switcheroo-ir/releases/download/v0.0.9/ml_switcheroo_ir-0.0.9-py3-none-any.whl" || pip install --no-deps -e ../ml-switcheroo-ir
pip install "ml-switcheroo-compiler @ https://github.com/SamuelMarks/ml-switcheroo-compiler/releases/download/v0.0.4/ml_switcheroo_compiler-0.0.4-py3-none-any.whl" || pip install --no-deps -e ../ml-switcheroo-compiler
pip install --no-deps "ml-ecosystem-snapshots @ https://github.com/SamuelMarks/ml-ecosystem-snapshots/releases/download/v0.0.9/ml_ecosystem_snapshots-0.0.9-py3-none-any.whl" || pip install --no-deps -e ../ml-ecosystem-snapshots
for repo in zero-jax zero-chex zero-flax zero-optax zero-orbax; do
  if [ -d "../$repo" ]; then
    pip install --no-build-isolation --no-deps -e "../$repo"
  fi
done
pip install --no-build-isolation --no-deps -e .
echo "Done!"
