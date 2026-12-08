# T-Head Zhenwu PPU quick start

Run a two-step GRPO smoke test on two colocated PPU-ZW810E cards. It uses a real
Qwen3-0.6B checkpoint, GSM8K rule-based rewards, Megatron training, and SGLang
async rollout, via the unmodified `tests/special_e2e/run_ppo_trainer_megatron.sh`
in verl `v0.9.1`. This is a single-node smoke test, not the repository's
[100-step acceptance baseline](../../development.md#acceptance-baseline-for-new-hardware-adaptation).

## Prepare the model and dataset

Follow the [installation guide](install_guidance.md). Stage a complete local
Hugging Face checkpoint for `Qwen/Qwen3-0.6B` and verl-format GSM8K
`train.parquet` and `test.parquet`. On a host with access to the model and data,
for example:

```bash
export VERL_SOURCE=/path/to/verl-v0.9.1
export MODEL_DIR="$PWD/Qwen3-0.6B"
export DATA_DIR="$PWD/gsm8k"
hf download Qwen/Qwen3-0.6B --local-dir "$MODEL_DIR"
python3 "$VERL_SOURCE/examples/data_preprocess/gsm8k.py" --local_save_dir "$DATA_DIR"
```

Copy both directories to the training host, or use already staged copies. For
an offline container, mount them read-only; the training command does not need
Hugging Face access. The model directory must include the weights, config and
tokenizer, not just the model ID.

## Run on two PPUs

Set the paths below (the Docker recipe sets `VERL_SOURCE`), then run this in
Bash. Use paths without spaces because the upstream launcher expands positional
Hydra overrides unquoted. Set `RAY_NODE_IP` explicitly if the hostname does not
resolve to the node's IPv4 address.

```bash
set -euo pipefail
export VERL_SOURCE="${VERL_SOURCE:-/path/to/verl-v0.9.1}"
export MODEL_PATH=/models/Qwen3-0.6B
export TRAIN_FILES=/data/gsm8k/train.parquet VAL_FILES=/data/gsm8k/test.parquet
export MODEL_ID=Qwen/Qwen3-0.6B
export CUDA_VISIBLE_DEVICES=0,1  # use the device indices assigned to the job
export VERL_PLATFORM=ppu VERL_USE_EXTERNAL_MODULES=verl_hardware_plugin
export VERL_USE_EXTERNAL_PLUGINS=none VERL_USE_UV=0 VEOMNI_VERBOSITY=ERROR
export RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1 RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
export NCCL_CUMEM_ENABLE=0 NCCL_NVLS_ENABLE=0 SGLANG_SAIL_FLA_CUDA=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 RAY_USAGE_STATS_ENABLED=0
export ENGINE=sglang ADV_ESTIMATOR=grpo NUM_GPUS=2
export COMMON_TP=2 COMMON_PP=1 COMMON_CP=1 COMMON_VPP=null
export ALL_OFFLOAD=False USE_DYNAMIC_BSZ=False MICRO_BSZ=1
export MAX_PROMPT_LENGTH=256 MAX_RESPONSE_LENGTH=256 TOTAL_TRAIN_STEPS=2
export VAL_BEFORE_TRAIN=False SAVE_FREQ=-1 TEST_FREQ=-1 PROFILE_ENABLE=False

for file in "$MODEL_PATH/config.json" "$MODEL_PATH/tokenizer.json" "$TRAIN_FILES" "$VAL_FILES"; do
    test -r "$file" || { echo "Missing local input: $file" >&2; exit 1; }
done
RAY_NODE_IP=${RAY_NODE_IP:-$(getent ahostsv4 "$(hostname)" | awk 'NR == 1 { print $1 }')}
: "${RAY_NODE_IP:?Set RAY_NODE_IP to the local IPv4 address}"
RUN_DIR=$(mktemp -d /tmp/verl-ppu-grpo.XXXXXXXX)
cd "$RUN_DIR"
env -u BASH_ENV bash "$VERL_SOURCE/tests/special_e2e/run_ppo_trainer_megatron.sh" \
    trainer.v1.trainer_mode=sync actor_rollout_ref.hybrid_engine=True \
    reward.reward_model.enable=False reward.num_workers=2 \
    actor_rollout_ref.actor.use_kl_loss=False actor_rollout_ref.actor.use_torch_compile=False \
    actor_rollout_ref.rollout.n=4 actor_rollout_ref.rollout.gpu_memory_utilization=0.20 \
    actor_rollout_ref.rollout.enforce_eager=True actor_rollout_ref.rollout.agent.num_workers=2 \
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=64 \
    +actor_rollout_ref.rollout.engine_kwargs.sglang.attention_backend=triton \
    +actor_rollout_ref.rollout.engine_kwargs.sglang.disable_piecewise_cuda_graph=True \
    +actor_rollout_ref.rollout.engine_kwargs.sglang.disable_custom_all_reduce=True \
    +actor_rollout_ref.rollout.engine_kwargs.sglang.context_length=640 \
    +actor_rollout_ref.rollout.engine_kwargs.sglang.max_total_tokens=4096 \
    +data.apply_chat_template_kwargs.enable_thinking=False \
    data.train_max_samples=16 data.val_max_samples=4 data.dataloader_num_workers=0 \
    global_profiler.tool=null \
    +ray_kwargs.ray_init.include_dashboard=False +ray_kwargs.ray_init.address=local \
    "+ray_kwargs.ray_init._node_ip_address=$RAY_NODE_IP" 2>&1 | tee "$RUN_DIR/run.log"
grep -E 'step:(1|2) - ' "$RUN_DIR/run.log"
```

- `COMMON_TP=2` shards both actor and rollout across the two devices. The trainer
  is synchronous and the actor shares devices with the async SGLang server;
  this is not disaggregated or async trainer mode.
- `ADV_ESTIMATOR=grpo`, four responses per prompt, and the GSM8K rule reward
  avoid a separate reward model. Disabling thinking and allowing 256 response
  tokens reduces the chance of truncating the `####` answer.
- `global_profiler.tool=null` avoids the upstream launcher's NVIDIA profiler
  default. `VERL_USE_UV=0` leaves vendor packages in place.

A smoke pass requires a clean exit and records for both steps with
`timing_s/gen`, `timing_s/update_actor`, and `timing_s/update_weights`. A step
with zero gradient does not demonstrate that parameters changed. For numerical
validation, require a finite nonzero `actor/grad_norm`, observe parameter changes,
and compare the same exported and SGLang read-back weight samples.

For the recorded eight-device FSDP and Megatron runs, see the
[benchmark report](benchmarks/qwen3_0_6b_gsm8k_grpo.md).
Multi-node training is not covered by this guide.
