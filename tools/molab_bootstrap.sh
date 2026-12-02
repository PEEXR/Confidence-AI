#!/bin/bash
# One-command Molab setup (RUNBOOK_5A section 1): repo, pipeline venv with the versions verified
# in Dec 2026, and model weights. Safe to re-run: every step skips what is already there.
#
#   curl -fsSL https://raw.githubusercontent.com/PEEXR/Confidence-AI/feat/reasoning-extension/tools/molab_bootstrap.sh \
#     | bash -s -- Qwen/Qwen3.5-27B Qwen/Qwen3.8-27B google/gemma-4-31B-it
#
# Arguments: HF repo ids to download (none = no weights). Weights download in the background
# while packages install; the script waits for both. Molab deletes files over 1 GB at shutdown,
# so weights are re-downloaded every session (outputs are synced off the box separately).
set -euo pipefail
REPO_DIR=${REPO_DIR:-/tmp/ca}
VENV=${VENV:-/tmp/ca-venv}
BRANCH=${BRANCH:-feat/reasoning-extension}
export HF_HOME=${HF_HOME:-/tmp/hf_home}
export HF_XET_HIGH_PERFORMANCE=1
LOG=${LOG:-/tmp/bootstrap.log}
t0=$(date +%s)
say() { echo "[bootstrap $(( $(date +%s) - t0 ))s] $*"; }

# Molab sets UV_PYTHON to the notebook's interpreter; the pipeline venv must not inherit it.
unset UV_PYTHON
PY="$VENV/bin/python"

if [ ! -d "$REPO_DIR/.git" ]; then
  say "cloning $BRANCH"
  git clone -q -b "$BRANCH" https://github.com/PEEXR/Confidence-AI.git "$REPO_DIR"
else
  git -C "$REPO_DIR" pull -q
fi
say "code $(git -C "$REPO_DIR" rev-parse --short HEAD)"

[ -x "$PY" ] || { say "creating venv"; uv venv -q "$VENV" --python 3.12; }
uv pip install -q --python "$PY" "huggingface_hub[hf_xet]"

pids=()
for repo in "$@"; do
  say "downloading $repo (background)"
  "$VENV/bin/hf" download "$repo" --quiet >"/tmp/dl_${repo//\//_}.log" 2>&1 &
  pids+=($!)
done

say "installing packages"
uv pip install -q --python "$PY" \
  "vllm==0.34.0" "transformers==5.22.2" accelerate "flash-linear-attention==0.6.0" \
  datasets pandas scipy scikit-learn statsmodels matplotlib sympy
# Precompiled FlashInfer kernels: not on PyPI, only on FlashInfer's own index. Without them vLLM
# falls back to Triton attention (Gemma ~3x slower). The sampler stays off (VLLM_USE_FLASHINFER_SAMPLER=0
# in build_vllm_engine) because its JIT needs nvcc, which Molab does not have.
uv pip install -q --python "$PY" --no-deps --index-url https://flashinfer.ai/whl "flashinfer-cubin==0.7.3"
# causal-conv1d does not build on sm_120 without nvcc; transformers uses its torch fallback (correct, slower HF extract).
"$PY" -c "import vllm, transformers, torch, fla; print('versions', vllm.__version__, transformers.__version__, torch.__version__, fla.__version__, torch.cuda.get_device_name(0))"

fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
[ "$fail" = 0 ] || { say "a download failed: see /tmp/dl_*.log"; exit 1; }
say "weights in $HF_HOME: $(du -sh "$HF_HOME" 2>/dev/null | cut -f1)"
say "done. Use: cd $REPO_DIR && export HF_HOME=$HF_HOME PYTHONUTF8=1 CODE_SHA=\$(git rev-parse HEAD); $PY ..."
