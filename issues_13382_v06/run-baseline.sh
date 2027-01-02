#!/bin/bash
# Run inside a one-GPU allocation. Keep dependencies, weights and caches out of the checkout.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ "$(git rev-parse HEAD)" == "$(cat V06/base.sha)" ]] || { echo 'Wrong upstream commit. See V06/README.md.' >&2; exit 1; }
git diff --exit-code --quiet HEAD -- vllm_omni || { echo 'Local source changes detected.' >&2; exit 1; }
: "${V06_RUNTIME:?Set V06_RUNTIME to a private scratch directory for this job}"
R=$V06_RUNTIME
[[ "$R" = /* ]] || { echo 'Use an absolute path for V06_RUNTIME.' >&2; exit 1; }
mkdir -p "$R"
export TMPDIR="$R" UV_CACHE_DIR="$R/uv-cache" HF_HOME="$R/hf" XDG_CACHE_HOME="$R/cache"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
export PATH="$R/env/bin:$R/tools/bin:$CUDA_HOME/bin:$PATH"
export PYTHONPYCACHEPREFIX="$R/pycache" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export TRITON_CACHE_DIR="$R/triton" TORCHINDUCTOR_CACHE_DIR="$R/inductor"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
if [[ ! -x "$R/env/bin/python" ]]; then
    PYTHON=${V06_PYTHON:-/usr/local/python/3.12.13/bin/python3}
    if ! command -v uv >/dev/null; then
        "$PYTHON" -m pip install --disable-pip-version-check --no-cache-dir --target "$R/tools" uv==0.14.0
    fi
    uv venv --python "$PYTHON" "$R/env"
fi
if [[ -s V06/requirements.lock ]]; then
    UV_HTTP_TIMEOUT=300 uv pip install --python "$R/env/bin/python" --no-deps -r V06/requirements.lock
fi
if [[ ! -e "$R/model/revision.txt" ]]; then
    "$R/env/bin/python" V06/get_assets.py "$R/model"
fi
(cd "$R/model/assets/token2wav_causal_vocoder" && sha256sum -c SHA256SUMS)
out="V06/results/$(date -u +%Y%m%dT%H%M%SZ)-single"
echo "Output: $out"
"$R/env/bin/python" -u V06/bench_setup.py "$R/model" "$out"
