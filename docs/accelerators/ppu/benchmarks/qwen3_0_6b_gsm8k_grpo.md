# Qwen3-0.6B GSM8K GRPO benchmark

This benchmark uses eight PPU-ZW810E devices, Qwen3-0.6B, the full GSM8K
train/test splits, GRPO with FSDP or Megatron training, and SGLang rollout.
It records the validated recipe, the matched 100-step NVIDIA H20 comparison
(including sampling accuracy), and completed 15-epoch runs.

Accuracy is evaluated with Qwen3 thinking enabled and sampling. Greedy decoding
is not a valid thinking-mode evaluation protocol for Qwen3 and is not used for
any accuracy conclusion in this report.

## PPU-ZW810E

### Recipe

| Item | Configuration |
| --- | --- |
| Devices | 8 × PPU-ZW810E (96 GiB each) |
| Runtime | SDK 2.1.0, torch `2.10.0+ppu2.1.0.cu130`, SGLang `0.5.12+ppu2.1.0.cu130`, Ray `2.55.1`, Transformers `5.9.0` |
| Training | GRPO, prompt batch 64, mini-batch 16, LR `1e-6`, KL coefficient `0.001` |
| Rollout | SGLang, TP 1, 5 samples per prompt, 1024 prompt/response tokens, eager execution, Triton attention |
| 100-step accuracy evaluation | Qwen3 thinking-on sampling on PPU and NVIDIA: `do_sample=True`, `n=4`, temperature `0.6`, top-p `0.95`, top-k `20`, seed `42`; full 1,319-problem GSM8K test split |
| Long-horizon accuracy evaluation | Qwen3 thinking-on sampling on PPU: `do_sample=True`, `n=5`, temperature `1.0`, top-p `1.0`, top-k `-1`; full 1,319-problem GSM8K test split |
| Matched baseline | 8 × NVIDIA H20, clean verl `v0.9.1`, same model/data and training recipe for the first 100 steps, SGLang `0.5.12`, torch `2.11.0`, Ray `2.58.0` |

### Conclusion

- **100-step training alignment passes.** Same-backend reward curves have
  Pearson correlation 0.981 (FSDP) and 0.967 (Megatron), with reward MAE
  0.017 and 0.023. The 100-step validation is completed under the same
  thinking-on sampling protocol on both PPU backends and NVIDIA H20.
- **100-step sampling accuracy matches NVIDIA H20.** Under the same
  thinking-on sampling protocol, PPU FSDP reaches 76.67% `mean@4` vs 76.27%
  on NVIDIA, and PPU Megatron reaches 76.42% vs 76.40%. The paired PPU−NVIDIA
  differences are +0.40 pp (95% CI [−0.72, +1.50]) and +0.02 pp
  (95% CI [−1.12, +1.16]), respectively.
- **Long-horizon training passes.** Both backends complete all 1,740 steps
  (15 epochs) without errors or hangs. Final GSM8K `mean@5` is 78.48% for
  FSDP and 79.33% for Megatron; the paired difference is +0.85 pp with a
  95% CI of [−0.64, +2.34] pp. Long-horizon accuracy does not collapse.
- **Measured performance is better on PPU for these runs.** Mean training step
  time is 24.8 s vs 28.2 s for FSDP and 28.0 s vs 41.8 s for Megatron
  (PPU vs H20). End-to-end 100-step wall time is 17% shorter for FSDP and 35%
  shorter for Megatron (1.21× and 1.54× speedup).

### Training logs

- SwanLab project: [verl_ppu](https://swanlab.cn/@zyfzjsc988/verl_ppu/v1/ai802p/runs).
- Matched 100-step runs: `lerv6fct` (FSDP) and `dmwy0jjv` (Megatron).
- Full 1,740-step runs: `t79l8jxg` (FSDP) and `f8qh7rh0` (Megatron); their
  offline SwanLab event files are retained with the experiment artifacts.
- The matched NVIDIA H20 100-step sampling validation is retained as a separate
  result package dated 2026-12-11; it uses the same 1,319-prompt test split and
  the same sampling protocol as the PPU comparison below.
- Raw SwanLab event files are not committed to the repository. They are binary
  experiment artifacts; the project link and retained training logs are the
  evidence used by this report.

### 100-step training and sampling accuracy comparison

The reward comparison uses the matched NVIDIA H20 run. Accuracy uses the same
thinking-on sampling protocol on both platforms: `n=4`, temperature `0.6`,
top-p `0.95`, top-k `20`, seed `42`, full 1,319-prompt GSM8K test split.
Earlier validation numbers from thinking-on greedy decoding are intentionally
excluded.

| Backend | Reward Pearson | Reward MAE | PPU `mean@4` | NVIDIA `mean@4` | PPU−NVIDIA | 95% CI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FSDP | 0.981 | 0.017 | 76.67% | 76.27% | +0.40 pp | [−0.72, +1.50] pp |
| Megatron | 0.967 | 0.023 | 76.42% | 76.40% | +0.02 pp | [−1.12, +1.16] pp |

The paired confidence intervals contain zero for both backends. `best@4` is
85.11% / 84.90% for PPU/NVIDIA FSDP and 85.63% / 85.20% for PPU/NVIDIA
Megatron.

![Training reward, PPU vs NVIDIA](../images/qwen3_0_6b_gsm8k_grpo/810E/training-reward-comparison.png)

![100-step sampling accuracy, PPU vs NVIDIA](../images/qwen3_0_6b_gsm8k_grpo/810E/sampling-accuracy-comparison.png)

### 100-step performance comparison

| Backend | 100-step wall time, PPU / NVIDIA | Mean step time, PPU / NVIDIA | P90 step time, PPU / NVIDIA | PPU speedup |
| --- | ---: | ---: | ---: | ---: |
| FSDP | 46m 56s / 56m 39s | 24.8 s / 28.2 s | 22.6 s / 26.6 s | 1.21× |
| Megatron | 52m 10s / 1h 20m 23s | 28.0 s / 41.8 s | 24.6 s / 38.2 s | 1.54× |

Wall time includes validation and checkpoint overhead. Mean and P90 step times
come from `timing_s/step` and cover training steps only. These are measured
results for the specified hardware and software builds, not normalized
cross-hardware claims.

![Step-time performance, PPU vs NVIDIA](../images/qwen3_0_6b_gsm8k_grpo/810E/performance-comparison.png)

### Long-horizon validation (15 epochs, 1,740 steps)

Status: **completed**. Both backends ran to completion with exit status 0.

| Backend | Steps | Wall time | Mean step time | Final `mean@5` | Final `best@5` | Mean reward, last 10 steps | Exit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FSDP | 1,740 | 11h 38m 31s | 20.66 s | 78.48% | 86.77% | 0.843 | 0 |
| Megatron | 1,740 | 12h 56m 09s | 22.62 s | 79.33% | 87.13% | 0.887 | 0 |

The paired prompt-level `mean@5` difference (Megatron − FSDP) is **+0.85 pp**,
95% CI **[−0.64, +2.34] pp** over 1,319 prompts. The confidence interval
contains zero, so the long-horizon accuracy is statistically indistinguishable
between the two backends.

![Thinking-on sampling accuracy at 100 and 1,740 steps](../images/qwen3_0_6b_gsm8k_grpo/810E/long-horizon-accuracy-comparison.png)

### Evaluation protocol

Qwen3 thinking mode generates a long reasoning trace before the final answer.
Greedy decoding is known to produce degenerate repetition for this model and is
therefore not a valid accuracy protocol. Every accuracy number in this report
uses non-greedy sampling:

```bash
+data.apply_chat_template_kwargs.enable_thinking=True
actor_rollout_ref.rollout.val_kwargs.do_sample=True
```

For the matched 100-step PPU/NVIDIA comparison:

```bash
actor_rollout_ref.rollout.val_kwargs.n=4
actor_rollout_ref.rollout.val_kwargs.temperature=0.6
actor_rollout_ref.rollout.val_kwargs.top_p=0.95
actor_rollout_ref.rollout.val_kwargs.top_k=20
```

For the 1,740-step PPU evaluation:

```bash
actor_rollout_ref.rollout.val_kwargs.n=5
actor_rollout_ref.rollout.val_kwargs.temperature=1.0
actor_rollout_ref.rollout.val_kwargs.top_p=1.0
actor_rollout_ref.rollout.val_kwargs.top_k=-1
```

### Reproduce

Use the shared [launcher](../../../../scripts/accelerators/ppu/run_qwen3_0_6b_grpo.sh)
for both platforms. Device-specific PPU settings come from
`scripts/accelerators/ppu/recipes/810E.env`. The NVIDIA runtime must provide
CUDA-compatible FSDP and SGLang 0.5.12; the PPU runtime must provide the matched
vendor SDK packages.

From the plugin checkout, export `VERL_SOURCE`, `MODEL_DIR` and `DATA_DIR` as in
the [quick start](../quick_start.md#prepare-the-model-and-dataset). Use a fresh
output directory for each run.

```bash
export PLUGIN_SOURCE="$PWD" PPU_DEVICE=810E
launcher="$PLUGIN_SOURCE/scripts/accelerators/ppu/run_qwen3_0_6b_grpo.sh"
HARDWARE=ppu TRAIN_BACKEND=fsdp TRAIN_STEPS=100 OUTPUT_DIR=ppu-fsdp-100 bash "$launcher"
HARDWARE=nvidia TRAIN_BACKEND=fsdp TRAIN_STEPS=100 OUTPUT_DIR=h20-fsdp-100 bash "$launcher"
unset TRAIN_STEPS
HARDWARE=ppu TRAIN_BACKEND=megatron OUTPUT_DIR=ppu-megatron-full bash "$launcher"
```

| Training length | Default `EVAL_PROTOCOL` | Validation samples | Default `RUN_TIMEOUT` |
| --- | --- | ---: | --- |
| 1–100 explicit steps | `matched` | 4 | `4h` |
| More than 100 steps or unset (15 epochs, 1,740 steps here) | `long_horizon` | 5 | `24h` |

Both presets enable thinking and sampling with the settings above. The launcher
sets SGLang's server seed to 42 for the shared training and validation server.
Training retains five responses per prompt. A server seed alone does not ensure
identical samples across platforms. Set `EVAL_PROTOCOL` and `RUN_TIMEOUT`
independently, for example `TRAIN_STEPS=100 EVAL_PROTOCOL=long_horizon RUN_TIMEOUT=6h`.
Extra Hydra overrides are forwarded last, e.g. `bash "$launcher" trainer.test_freq=10`.
Keep validation frequency and sampling fixed across timed runs. In-training
validation contributes to wall time, so a separate checkpoint evaluation does
not have the same timing cost.

`environment.txt` records the preset and timeout. Check `run.log` for the final
overrides. `launcher_exit_status` preserves the command exit code (normally 124
on timeout). `last_logged_step` is the last training step with console timing
metrics, or `unknown` if none was logged. It may differ from the last checkpoint.
