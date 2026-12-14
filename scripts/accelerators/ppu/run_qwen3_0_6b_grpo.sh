#!/usr/bin/env bash
# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.
# Matched 8-device Qwen3-0.6B GRPO for PPU and NVIDIA.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
baseline=${BASELINE_SCRIPT:-$here/baseline_grpo_gsm8k.sh}
[[ -f $baseline ]] || baseline="$here/../../baseline_grpo_gsm8k.sh"
: "${VERL_SOURCE:?Set VERL_SOURCE to a clean upstream verl v0.9.1 checkout}"
: "${MODEL_DIR:?Set MODEL_DIR to the local Qwen3-0.6B checkpoint}"
: "${DATA_DIR:?Set DATA_DIR to the directory with the GSM8K train/test Parquet files}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR to a new run directory}"
export VERL_SOURCE MODEL_DIR DATA_DIR
VERL_SOURCE=$(realpath "$VERL_SOURCE")
MODEL_DIR=$(realpath "$MODEL_DIR")
DATA_DIR=$(realpath "$DATA_DIR")
baseline=$(realpath "$baseline")
export HARDWARE=${HARDWARE:-nvidia} TRAIN_BACKEND=${TRAIN_BACKEND:-fsdp}
case "$HARDWARE" in nvidia|ppu) ;; *) echo 'HARDWARE must be nvidia or ppu' >&2; exit 2;; esac
case "$TRAIN_BACKEND" in fsdp|megatron) ;; *) echo 'TRAIN_BACKEND must be fsdp or megatron' >&2; exit 2;; esac
steps=${TRAIN_STEPS:-}
if [[ -n $steps && ! $steps =~ ^[1-9][0-9]*$ ]]; then
    echo 'TRAIN_STEPS must be a positive integer when set' >&2
    exit 2
fi
# Pick the time budget by run length, even when overriding the sampling protocol.
if [[ -n $steps && $steps -le 100 ]]; then
    protocol=${EVAL_PROTOCOL:-matched}
    run_timeout=${RUN_TIMEOUT:-4h}
else
    protocol=${EVAL_PROTOCOL:-long_horizon}
    run_timeout=${RUN_TIMEOUT:-24h}
fi
case "$protocol" in
    matched)      val_n=4 val_temperature=0.6 val_top_p=0.95 val_top_k=20 ;;
    long_horizon) val_n=5 val_temperature=1.0 val_top_p=1.0 val_top_k=-1 ;;
    *) echo 'EVAL_PROTOCOL must be matched or long_horizon' >&2; exit 2 ;;
esac
eval_args=(
    +data.apply_chat_template_kwargs.enable_thinking=True
    actor_rollout_ref.rollout.val_kwargs.do_sample=True
    "actor_rollout_ref.rollout.val_kwargs.n=$val_n"
    "actor_rollout_ref.rollout.val_kwargs.temperature=$val_temperature"
    "actor_rollout_ref.rollout.val_kwargs.top_p=$val_top_p"
    "actor_rollout_ref.rollout.val_kwargs.top_k=$val_top_k"
    +actor_rollout_ref.rollout.engine_kwargs.sglang.random_seed=42
)
device_label=$HARDWARE
if [[ $HARDWARE == ppu ]]; then
    export PPU_DEVICE=${PPU_DEVICE:-810E}
    recipe="$here/recipes/${PPU_DEVICE}.env"
    [[ -f $recipe ]] || { echo "Unknown PPU recipe: $PPU_DEVICE" >&2; exit 2; }
    # shellcheck disable=SC1090
    source "$recipe"
    if [[ ${PPU_RECIPE_STATUS:-incomplete} != ready ]]; then
        echo "PPU recipe '$PPU_DEVICE' is incomplete; populate $recipe before running" >&2
        exit 2
    fi
    device_label="ppu_${PPU_DEVICE}"
fi
commit=1876b06d0a3e4e71e06230be10af14492ca8a75b
[[ $(git -C "$VERL_SOURCE" rev-parse HEAD) == "$commit" && -z $(git -C "$VERL_SOURCE" status --porcelain -- verl/) ]] || {
    echo "Expected unmodified verl v0.9.1 ($commit)" >&2; exit 2;
}
export PYTHONPATH="$VERL_SOURCE"
export VERL_PLATFORM=$HARDWARE VERL_USE_EXTERNAL_PLUGINS=none VERL_USE_UV=0
unset VERL_USE_EXTERNAL_MODULES BASH_ENV RAY_ADDRESS CUDA_DEVICE_MAX_CONNECTIONS
if [[ $HARDWARE == ppu ]]; then
    : "${PLUGIN_SOURCE:?Set PLUGIN_SOURCE to the PPU plugin checkout}"
    if [[ -n ${PPU_RUNTIME_ENV:-} ]]; then source "$PPU_RUNTIME_ENV"; fi
    export PLUGIN_SOURCE=$(realpath "$PLUGIN_SOURCE")
    export PYTHONPATH="$PLUGIN_SOURCE:$VERL_SOURCE"
    export VERL_USE_EXTERNAL_MODULES=verl_hardware_plugin SGLANG_SAIL_FLA_CUDA=0
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1 RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0 RAY_USAGE_STATS_ENABLED=0
export NCCL_CUMEM_ENABLE=0 NCCL_NVLS_ENABLE=0
export VEOMNI_VERBOSITY=ERROR HYDRA_FULL_ERROR=1 VERL_LOGGING_LEVEL=INFO PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 WANDB_MODE=disabled
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export DEVICE=gpu INFER_BACKEND=sglang NNODES=1 NGPUS_PER_NODE=8
export TRAIN_BATCH_SIZE=64 PPO_MINI_BATCH_SIZE=16 MAX_PROMPT_LENGTH=1024 MAX_RESPONSE_LENGTH=1024
export PPO_MAX_TOKEN_LEN_PER_GPU=24576 ACTOR_LR=1e-6 KL_LOSS_COEF=0.001 ENTROPY_COEFF=0
export ROLLOUT_TP=1 ROLLOUT_N=5 ROLLOUT_GPU_MEM_UTIL=0.3 SAVE_FREQ=20 TEST_FREQ=5 TOTAL_EPOCHS=15
export PROJECT_NAME=verl_grpo_gsm8k_math EXPERIMENT_NAME=qwen3_0.6b_grpo_sglang_${TRAIN_BACKEND}_${device_label}_${steps:-epochs}
export RAY_TMPDIR=$(mktemp -d /tmp/vr-grpo8.XXXXXX)
RAY_NODE_IP=${RAY_NODE_IP:-$(getent ahostsv4 "$(hostname)" | awk 'NR==1{print $1}')}
: "${RAY_NODE_IP:?Set RAY_NODE_IP to the local IPv4 address}"
mkdir -- "$OUTPUT_DIR"
cd -- "$OUTPUT_DIR"
precheck() {
    date -Is
    printf 'verl_commit=%s\n' "$commit"
    printf 'hardware=%s\ndevice=%s\nbackend=%s\nsteps=%s\n' "$HARDWARE" "${PPU_DEVICE:-n/a}" "$TRAIN_BACKEND" "${steps:-epochs}"
    printf 'eval_protocol=%s\nrun_timeout=%s\n' "$protocol" "$run_timeout"
    printf '%s\n' "${eval_args[@]}"
    if [[ $HARDWARE == ppu ]]; then
        git -C "$PLUGIN_SOURCE" rev-parse HEAD || return
        ppu-smi || return
    else
        nvidia-smi || return
    fi
    python3 - <<'PY' || return
from importlib.metadata import PackageNotFoundError, version
import torch
import verl
from pathlib import Path
import os
from verl.plugin.platform import get_platform

assert Path(verl.__file__).resolve().is_relative_to(Path(os.environ['VERL_SOURCE'])), verl.__file__
assert get_platform().vendor_name == {'ppu': 'thead', 'nvidia': 'nvidia'}[os.environ['HARDWARE']]
assert torch.cuda.device_count() == 8
assert version('verl') == '0.9.1' and version('sglang').partition('+')[0] == '0.5.12'
if os.environ['TRAIN_BACKEND'] == 'megatron':
    assert version('megatron-core') == '0.18.0' and version('megatron-bridge') == '0.5.2'
for item in os.environ.get('PPU_EXPECTED_VERSIONS', '').split():
    name, want = item.split('=', 1)
    have = version(name)
    assert have == want, f'expected {name}=={want}; found {have}'
for package in ('verl', 'torch', 'sglang', 'sglang-kernel', 'ray', 'transformers', 'flash-attn', 'swanlab',
                'megatron-core', 'megatron-bridge', 'transformer-engine'):
    try:
        print(f'{package}=={version(package)}')
    except PackageNotFoundError:
        print(f'{package}: not installed')
PY
    sha256sum "$DATA_DIR/train.parquet" "$DATA_DIR/test.parquet" "$MODEL_DIR/config.json" \
        "$MODEL_DIR/tokenizer.json" "$MODEL_DIR/model.safetensors"
}
precheck 2>&1 | tee environment.txt
logger='trainer.logger=[console]'
if [[ -n ${SWANLAB_MODE:-} ]]; then
    python3 -c 'import swanlab'
    export SWANLAB_MODE SWANLAB_LOG_DIR="$PWD/swanlog"
    logger='trainer.logger=[console,swanlab]'
fi
backend_args=()
if [[ $TRAIN_BACKEND == megatron ]]; then
    python3 - "$baseline" "$PWD/megatron-baseline.sh" <<'PY'
from pathlib import Path
import sys
src, dst = map(Path, sys.argv[1:])
text = src.read_text()
changes = {
    'actor_rollout_ref.actor.fsdp_config.param_offload=True': 'actor_rollout_ref.actor.megatron.param_offload=True',
    'actor_rollout_ref.actor.fsdp_config.optimizer_offload=True': 'actor_rollout_ref.actor.megatron.optimizer_offload=True',
    'actor_rollout_ref.ref.fsdp_config.param_offload=True': 'actor_rollout_ref.ref.megatron.param_offload=True',
}
for old, new in changes.items():
    assert text.count(old) == 1, old
    text = text.replace(old, new)
dst.write_text(text)
PY
    baseline="$PWD/megatron-baseline.sh"
    backend_args=(model_engine=megatron
        actor_rollout_ref.actor.megatron.tensor_model_parallel_size=2
        actor_rollout_ref.actor.megatron.pipeline_model_parallel_size=1
        actor_rollout_ref.actor.megatron.context_parallel_size=1
        actor_rollout_ref.actor.megatron.use_mbridge=True
        actor_rollout_ref.actor.megatron.vanilla_mbridge=False
        actor_rollout_ref.actor.megatron.override_transformer_config.attention_backend=auto)
fi
step_args=()
if [[ -n $steps ]]; then
    step_args=("trainer.total_training_steps=$steps")
fi
rc=0
timeout --kill-after=60s "$run_timeout" bash -o pipefail -x "$baseline" "${backend_args[@]}" "${step_args[@]}" \
    "${eval_args[@]}" \
    trainer.resume_mode=disable "$logger" trainer.default_local_dir="$PWD/checkpoints" \
    actor_rollout_ref.actor.use_torch_compile=False \
    +actor_rollout_ref.rollout.engine_kwargs.sglang.attention_backend=triton \
    +actor_rollout_ref.rollout.engine_kwargs.sglang.disable_piecewise_cuda_graph=True \
    +actor_rollout_ref.rollout.engine_kwargs.sglang.disable_custom_all_reduce=True \
    actor_rollout_ref.rollout.enforce_eager=True \
    global_profiler.tool=null \
    +ray_kwargs.ray_init.include_dashboard=False +ray_kwargs.ray_init.address=local \
    "+ray_kwargs.ray_init._node_ip_address=$RAY_NODE_IP" \
    data.dataloader_num_workers=0 "$@" >run.log 2>&1 || rc=$?
printf '%s\n' "$rc" >launcher_exit_status
# The final validation can time out before a step reaches the console logger.
awk '/timing_s\/step/ && match($0, /step:[0-9]+ - /) { step = substr($0, RSTART + 5, RLENGTH - 8) }
     END { print (step == "" ? "unknown" : step) }' run.log >last_logged_step
if [[ $rc == 124 ]]; then
    printf 'Training timed out after %s (last logged step: %s)\n' "$run_timeout" "$(<last_logged_step)" >&2
fi
printf 'Training exit code: %s (log: %s/run.log)\n' "$rc" "$PWD"
exit "$rc"
