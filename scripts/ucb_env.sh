#!/usr/bin/env bash
# Source from the repository root. Only the coordinator may request creation.
# A shared absolute path lets other checkouts and the two nodes reuse one uv env.
ucb_activate_project() {
    local mode=${1:---require}
    if [[ -z ${UCB_PROJ_ENV:-} && ${VIRTUAL_ENV:-} == */ucb_proj ]]; then
        UCB_PROJ_ENV=$VIRTUAL_ENV
    fi
    export UCB_PROJ_ENV=${UCB_PROJ_ENV:-"$PWD/ucb_proj"}
    if [[ "$UCB_PROJ_ENV" != /*/ucb_proj ]]; then
        echo "Set UCB_PROJ_ENV to an absolute shared path ending in /ucb_proj." >&2
        return 1
    fi
    unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE
    export PYTHONNOUSERSITE=1
    if [[ "$mode" == --create && ! -e "$UCB_PROJ_ENV" && ! -L "$UCB_PROJ_ENV" ]]; then
        (umask 077; uv venv --python 3.11 --prompt ucb_proj "$UCB_PROJ_ENV") || return 1
    fi
    if [[ ! -x "$UCB_PROJ_ENV/bin/python" || ! -f "$UCB_PROJ_ENV/bin/activate" ]] ||
       ! grep -Eq '^uv[[:space:]]*=' "$UCB_PROJ_ENV/pyvenv.cfg"; then
        echo "Expected the shared uv environment ucb_proj. Run setup on the coordinator first." >&2
        return 1
    fi
    source "$UCB_PROJ_ENV/bin/activate" || return 1
    export UCB_PYTHON="$UCB_PROJ_ENV/bin/python"
    export UV_PROJECT_ENVIRONMENT="$UCB_PROJ_ENV" UV_PYTHON="$UCB_PYTHON"
    # Reuse one private model cache across checkouts and compute nodes.
    export P3_MODEL_CACHE=${P3_MODEL_CACHE:-"${UCB_PROJ_ENV%/*}/cache/ucb_proj-models"}
    if [[ "$P3_MODEL_CACHE" != /* ]]; then
        echo "P3_MODEL_CACHE must be an absolute shared path" >&2
        return 1
    fi
    export HF_HUB_CACHE="$P3_MODEL_CACHE/hub" TORCH_HOME="$P3_MODEL_CACHE/torch"
    export HF_XET_CACHE="$P3_MODEL_CACHE/xet" HF_DATASETS_CACHE="$P3_MODEL_CACHE/datasets"
    unset TRANSFORMERS_CACHE HUGGINGFACE_HUB_CACHE
    export PYTHONPATH="$PWD"
    "$UCB_PYTHON" -I - <<'PY'
import os, sys, pathlib, shutil
root = pathlib.Path(os.environ["UCB_PROJ_ENV"])
if (sys.version_info[:2] != (3, 11) or sys.prefix == sys.base_prefix
        or pathlib.Path(sys.prefix).resolve() != root.resolve()
        or pathlib.Path(os.environ["VIRTUAL_ENV"]).resolve() != root.resolve()
        or shutil.which("python") != str(root / "bin/python")
        or "include-system-site-packages = false" not in (root / "pyvenv.cfg").read_text().lower()):
    raise SystemExit("Expected an isolated Python 3.11 runtime in ucb_proj")
PY
}
ucb_activate_project "${1:---require}" || return 1
