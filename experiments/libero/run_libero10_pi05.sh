#!/usr/bin/env bash
# EPISODES=2 TASK_IDS='[0]' BATCH_SIZE=2 for a complete smoke test.
# Benchmark batch sizes with EPISODE_LENGTH=50 in separate output directories.
set -euo pipefail
RPS_REPO_ROOT="${RPS_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$RPS_REPO_ROOT"
export PYTHONPATH="$RPS_REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
PI05_PYTHON="${PI05_PYTHON:-/home/lab/miniforge3/envs/vla-libero/bin/python}"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-$RPS_REPO_ROOT/out/config/libero}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$RPS_REPO_ROOT/out/config/matplotlib}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$RPS_REPO_ROOT/out/cache/torchinductor}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$RPS_REPO_ROOT/out/cache/triton}"
if [[ ! -f "$LIBERO_CONFIG_PATH/config.yaml" ]]; then
  mkdir -p "$LIBERO_CONFIG_PATH"
  printf 'n\n' | "$PI05_PYTHON" -c 'import libero.libero'
fi
POLICY="${POLICY:-$RPS_REPO_ROOT/data/pi05_libero/offline}"
EPISODES="${EPISODES:-10}"
BATCH_SIZE="${BATCH_SIZE:-5}"
TASK_IDS="${TASK_IDS:-}"
SEED="${SEED:-1000}"
EPISODE_LENGTH="${EPISODE_LENGTH:-}"
RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)-$$}"
OUTPUT_DIR="${OUTPUT_DIR:-$RPS_REPO_ROOT/out/libero/pi05/vanilla/libero10-$RUN_ID}"
[[ -f "$POLICY/pinned_sources.json" ]] || { echo 'Run python -m experiments.libero.prepare_pi05 first.' >&2; exit 1; }
if (( EPISODES % BATCH_SIZE != 0 )); then
  echo 'BATCH_SIZE must divide EPISODES, to avoid surplus rollouts.' >&2
  exit 1
fi
args=(--seed="$SEED" --policy.path="$POLICY" --policy.device=cuda
  --policy.dtype=bfloat16 --policy.use_amp=false --policy.gradient_checkpointing=false
  --policy.compile_model="${COMPILE_MODEL:-false}"
  --env.type=libero --env.task=libero_10 --env.control_mode=relative
  --env.init_states=true --env.hard_reset=true --env.max_parallel_tasks=1
  --eval.batch_size="$BATCH_SIZE" --eval.n_episodes="$EPISODES"
  --eval.use_async_envs=true --output_dir="$OUTPUT_DIR")
[[ -z "$TASK_IDS" ]] || args+=(--env.task_ids="$TASK_IDS")
[[ -z "$EPISODE_LENGTH" ]] || args+=(--env.episode_length="$EPISODE_LENGTH")
"$PI05_PYTHON" -m research.evaluation.provenance --output-dir "$OUTPUT_DIR" \
  --policy "$POLICY" --episodes "$EPISODES" --task-ids "$TASK_IDS" --seed "$SEED" \
  --episode-length "$EPISODE_LENGTH" --batch-size "$BATCH_SIZE"
cp "$POLICY/pinned_sources.json" "$OUTPUT_DIR/"
"$PI05_PYTHON" -m pip freeze > "$OUTPUT_DIR/pip-freeze.txt"
printf '%q ' "$PI05_PYTHON" -m experiments.libero.eval_pi05 "${args[@]}" > "$OUTPUT_DIR/command.txt"
nvidia-smi > "$OUTPUT_DIR/gpu-start.txt"
nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw,temperature.gpu \
  --format=csv -l 2 > "$OUTPUT_DIR/gpu.csv" &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true' EXIT
"$PI05_PYTHON" -u -m experiments.libero.eval_pi05 "${args[@]}" 2>&1 | tee "$OUTPUT_DIR/eval.log"
