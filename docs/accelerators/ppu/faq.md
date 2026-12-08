# T-Head Zhenwu PPU FAQ

## Why does verl select NVIDIA even though `ppu-smi` sees cards?

The vendor PyTorch build exposes `torch.cuda`, so CUDA availability alone does
not identify a PPU. Set `VERL_PLATFORM=ppu` and
`VERL_USE_EXTERNAL_MODULES=verl_hardware_plugin` before starting the driver and
Ray workers. If using an existing Ray cluster, verify the same settings and
Python environment in the workers. Check the runtime with:

```bash
ppu-smi
python3 - <<'PY'
from importlib.metadata import version
import torch
import verl
from verl.plugin.platform import get_platform

p = get_platform()
print('platform:', p.vendor_name, p.device_name, p.ray_resource_name())
print('verl:', version('verl'), verl.__file__)
print('torch:', version('torch'), 'visible devices:', torch.cuda.device_count())
print('sglang:', version('sglang'), 'sglang-kernel:', version('sglang-kernel'))
PY
```

The expected platform is `thead cuda GPU`. Use PyTorch distribution metadata
for the vendor build suffix; `torch.__version__` may not include it.
If zero devices are visible, check container device mappings and
`CUDA_VISIBLE_DEVICES` before debugging verl.

## Why are Ray placement groups pending or why does Ray hang on startup?

PPU uses Ray's built-in `GPU` resource, not a custom `PPU` resource. Check that
`NUM_GPUS`, the visible device list, and the requested tensor parallel sizes
match. Use `ray status` for an existing cluster. For single-node offline
runs, the [quick start](quick_start.md) starts a local Ray instance and passes
its IPv4 address explicitly. Keep `RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1`
for that documented configuration.

## Why does the SGLang adapter reject my runtime, or stall during weight sync?

The adapter checks verl `0.9.1` and SGLang `0.5.12` (the vendor local build suffix
is allowed). Verify the actual imports and the pinned vendor builds in the
[installation guide](install_guidance.md). In the normal named-tensor sync path,
all inference TP ranks must wait after each IPC bucket. The final `ipc_collect()`
runs after the last bucket and before cache flush. Use the worker logs to check
where the transfer stops and verify that all TP ranks joined the same group.

On the stock vendor helper the plugin reports `Installed PPU SGLang per-bucket
IPC barrier` and `Installed PPU SGLang final IPC cleanup` at INFO level. The
Docker image already has the bucket barrier, so only the final cleanup hook
needs to be installed there. Do not stack another copy of the IPC patch. If
Docker rejects the helper checksum, check for a `PYTHONPATH` overlay or a
mismatched vendor build rather than bypassing the check.

## Does a zero reward or gradient mean that weight sync is broken?

Not necessarily. GRPO needs different rewards within a prompt's group to give
that group a learning signal. Inspect the answers for response truncation and
the GSM8K `####` final-answer format. For Qwen3-0.6B, try a longer generation
budget, disable thinking, or use an easier subset without changing the reward
function. Actor and sync timing prove that the path ran, not that weights
changed. See the [quick start](quick_start.md#run-on-two-ppus) for the numerical
checks to make that distinction.

## What is outside the validated scope?

This integration covers colocated FSDP + SGLang and Megatron + SGLang with
named-tensor IPC. vLLM, disaggregated or multi-node training, dedicated
LoRA/delta weight transfer, and NVIDIA profiling are not validated by these
guides. The [Qwen3-0.6B eight-card benchmark](benchmarks/qwen3_0_6b_gsm8k_grpo.md)
records the matched 100-step reward and performance comparison and the completed
15-epoch runs. Accuracy is reported with Qwen3 thinking-on sampling; greedy
decoding is not used for thinking-mode accuracy.
