#!/usr/bin/env bash
set -euo pipefail

export UV_DYNAMIC_VERSIONING_BYPASS="2.2.0"
export PDM_BUILD_SCM_VERSION="2.2.0"

REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"

_requirements_fingerprint() {
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 \
      "$REPO_ROOT/requirements.txt" \
      "$REPO_ROOT/requirements-test.txt" \
      "$REPO_ROOT/requirements-dev.txt" | shasum -a 256 | awk '{print substr($1, 1, 16)}'
  elif command -v sha256sum >/dev/null 2>&1; then
    sha256sum \
      "$REPO_ROOT/requirements.txt" \
      "$REPO_ROOT/requirements-test.txt" \
      "$REPO_ROOT/requirements-dev.txt" | sha256sum | awk '{print substr($1, 1, 16)}'
  else
    cksum \
      "$REPO_ROOT/requirements.txt" \
      "$REPO_ROOT/requirements-test.txt" \
      "$REPO_ROOT/requirements-dev.txt" | cksum | awk '{print $1}'
  fi
}

REQS_FINGERPRINT="$(_requirements_fingerprint)"
READY_MARKER=".ready_${REQS_FINGERPRINT}"

_is_ready_venv() {
  local venv_dir="$1"
  [ -x "$venv_dir/bin/python3" ] || return 1
  if [ -f "$venv_dir/$READY_MARKER" ]; then
    [ -x "$venv_dir/bin/ruff" ] || command -v ruff >/dev/null 2>&1 || return 1
    return 0
  fi
  "$venv_dir/bin/python3" -c '
import importlib.metadata as md
from pathlib import Path
import sys
if sys.version_info < (3, 10):
    raise SystemExit(1)
import absl, cdd, griffe, interrogate, ml_ecosystem_snapshots, ml_switcheroo_compiler, ml_switcheroo_ir, ml_switcheroo_types, mypy, numpy, parameterized, pydantic, pytest, pytest_cov
import zero_chex, zero_grain, zero_jax, zero_optax, zero_orbax
if tuple(int(part) for part in md.version("zero-jax").split(".")[:3]) < (0, 12, 2):
    raise SystemExit(1)
prefix = Path(sys.prefix).resolve()
for mod in (zero_chex, zero_jax, zero_optax, zero_orbax):
    mod_file = mod.__file__
    if mod_file is None or not Path(mod_file).resolve().is_relative_to(prefix):
        raise SystemExit(1)
' >/dev/null 2>&1 || return 1
  [ -x "$venv_dir/bin/ruff" ] || command -v ruff >/dev/null 2>&1 || return 1
  rm -f "$venv_dir"/.ready_* 2>/dev/null || true
  touch "$venv_dir/$READY_MARKER" 2>/dev/null || true
  return 0
}

_find_uv() {
  if [ -x "$HOME/.local/bin/uv" ]; then
    printf '%s\n' "$HOME/.local/bin/uv"
  elif command -v uv >/dev/null 2>&1; then
    command -v uv
  fi
}

_run_pip() {
  local py_exec="$1"
  local uv_exec="$2"
  shift 2
  if [ -n "$uv_exec" ]; then
    "$uv_exec" pip install --python "$py_exec" "$@"
  else
    "$py_exec" -m pip install "$@"
  fi
}

_install_env_deps() {
  local py_exec="$1"
  local uv_exec="$2"
  shift 2
  _run_pip "$py_exec" "$uv_exec" "$@" -r "$REPO_ROOT/requirements-dev.txt"
  _run_pip "$py_exec" "$uv_exec" "$@" --no-build-isolation --no-deps -e "$REPO_ROOT"
}

_bootstrap_cache_venv() {
  local cache_venv="$1"
  local uv_bin
  uv_bin="$(_find_uv)"

  if [ -n "$uv_bin" ]; then
    "$uv_bin" venv --quiet --seed --python 3.12 --clear "$cache_venv" >/dev/null
    _install_env_deps "$cache_venv/bin/python" "$uv_bin" --quiet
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
    "$cache_venv/bin/python" -m pip install --quiet --upgrade pip
    _install_env_deps "$cache_venv/bin/python" "" --quiet
  fi
}

if [ "${1:-}" = "--exec" ]; then
  shift
  ACTIVE_VENV=""
  if _is_ready_venv "$REPO_ROOT/.venv"; then
    ACTIVE_VENV="$REPO_ROOT/.venv"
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
  export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
  exec "$@"
fi

echo "Setting up local editable environment..."
PY_EXEC="$(command -v python3 || command -v python)"
UV_EXEC=""
if ! "$PY_EXEC" -m pip --version >/dev/null 2>&1; then
  UV_EXEC="$(_find_uv)"
fi
if [ -n "$UV_EXEC" ]; then
  "$UV_EXEC" pip uninstall --python "$PY_EXEC" zero-flax ml-switcheroo >/dev/null 2>&1 || true
else
  "$PY_EXEC" -m pip uninstall -y zero-flax ml-switcheroo >/dev/null 2>&1 || true
fi
_install_env_deps "$PY_EXEC" "$UV_EXEC"
echo "Done!"
