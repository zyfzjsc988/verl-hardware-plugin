# T-Head Zhenwu PPU User Guide

## Introduction

This integration uses an unmodified verl `v0.9.1` checkout
(`1876b06d0a3e4e71e06230be10af14492ca8a75b`) with FSDP or Megatron training and
SGLang async rollout on PPU-ZW810E.

## Directory Structure

```text
docs/accelerators/ppu/
├── README.md              # Platform overview
├── install_guidance.md    # Prerequisites, installation, and device checks
├── quick_start.md         # Single-node GRPO smoke test
├── faq.md                 # Troubleshooting and validation limits
├── benchmarks/            # Reports: <model>_<dataset>_<algorithm>.md
└── images/                # Images: <model>_<dataset>_<algorithm>/<device>/
```

## Platform Summary

| Item | Description |
| --- | --- |
| Validated device | PPU-ZW810E (96 GiB per card in the recorded run) |
| Validation status | FSDP and Megatron + SGLang; 100-step matched comparison and 1,740-step runs completed |
| Platform key | `ppu` |
| Device type | `cuda` (CUDA-compatible) |
| Vendor identifier | `thead` |
| Communication backend | NCCL API backed by PCCL |
| Visibility / Ray resource | `CUDA_VISIBLE_DEVICES` / `GPU` |
| Platform selection | Set `VERL_PLATFORM=ppu` explicitly in the driver and workers |

## Getting Started

- [Installation Guide](install_guidance.md) — prepare the SDK 2.1.0 runtime, build the image or install in an existing runtime, and verify device access.
- [Quick Start](quick_start.md) — run a two-device Megatron + SGLang GRPO smoke test on local GSM8K data.
- [FAQ](faq.md) — diagnose platform selection, Ray scheduling, and weight synchronization.

Set these before importing verl or starting Ray workers. The container sets them by default:

```bash
export VERL_PLATFORM=ppu
export VERL_USE_EXTERNAL_MODULES=verl_hardware_plugin
export VERL_USE_UV=0
```

Set `CUDA_VISIBLE_DEVICES` to the devices allocated to your job. The plugin uses
Ray's built-in `GPU` resource; no custom `PPU` resource is needed. The quick start
shows the visibility and offline settings for a local Ray instance.

## v0.9.1 Adaptation List

- The PPU platform exposes the vendor SDK's torch CUDA interface and PCCL via
  the standard CUDA/Ray interfaces; it does not replace the training engine.
- When PPU is selected on a PPU runtime, registration redirects only the stock
  SGLang async rollout adapter. It does not import SGLang until the rollout
  resolves that adapter. The [IPC patch](../../../verl_hardware_plugin/accelerators/ppu/patches/sglang_ipc_patch.py)
  adds a barrier on the inference tensor-parallel group after every named-tensor
  bucket only if the SGLang helper does not already have one. It calls
  `torch.cuda.ipc_collect()` after the final bucket before the cache flush.
  The plugin does not touch delta or dedicated LoRA weight sync, other platforms,
  or installed source files.

The [PPU IPC regression tests](../../../tests/accelerators/ppu/test_sglang_ipc_patch.py)
cover registration isolation, the pinned API contract, weight sync ordering,
and idempotence. They can run with `python3 -m pytest -q tests/accelerators/ppu`
against verl `v0.9.1` without importing SGLang or requiring devices.

## Benchmark

Reports follow `benchmarks/<model>_<dataset>_<algorithm>.md`; images live under
`images/<model>_<dataset>_<algorithm>/<device>/`.

- [Qwen3-0.6B GSM8K GRPO on eight PPU-ZW810E devices](benchmarks/qwen3_0_6b_gsm8k_grpo.md)
  covers FSDP and Megatron, the matched 100-step NVIDIA H20 comparison, and the
  completed 15-epoch long-horizon runs. Accuracy uses thinking-on sampling; the
  report documents the protocol and why greedy decoding is excluded. The shared launcher is
  `scripts/accelerators/ppu/run_qwen3_0_6b_grpo.sh`; device-specific runtime
  recipes live in `scripts/accelerators/ppu/recipes/` and are selected with
  `PPU_DEVICE`. Set `TRAIN_STEPS=100` for matched validation (4h timeout).
  Omitting it selects 15 epochs with long-horizon validation (24h timeout).
  See [reproduction instructions](benchmarks/qwen3_0_6b_gsm8k_grpo.md#reproduce)
  for `EVAL_PROTOCOL`, `RUN_TIMEOUT` and additional Hydra overrides.
