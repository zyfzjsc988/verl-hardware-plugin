# Licensed under the Apache License, Version 2.0.
"""Exercise the real launcher and baseline without starting Ray or requiring devices."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

LAUNCHER = Path(__file__).resolve().parents[3] / "scripts/accelerators/ppu/run_qwen3_0_6b_grpo.sh"


class TestGrpoLauncher(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in ("train.parquet", "test.parquet", "config.json", "tokenizer.json", "model.safetensors"):
            (self.root / name).touch()

        def stub(name, body):
            path = self.root / name
            path.write_text("#!/bin/bash\n" + body + "\n")
            path.chmod(0o755)

        stub("git", 'if [[ $3 == rev-parse ]]; then echo 1876b06d0a3e4e71e06230be10af14492ca8a75b; fi')
        stub("nvidia-smi", "exit 0")
        stub("ppu-smi", "exit 0")
        stub("mktemp", 'echo "$VERL_SOURCE"')
        # Skip device checks, execute the Megatron rewrite, capture the final trainer argv.
        stub(
            "python3",
            r"""
if [[ $1 == -m ]]; then
    printf '%s\n' "$@" >args
    echo 'step:17 - training/global_step:17 - timing_s/step:22'
    echo 'step:18 - val/accuracy:0.8'
    if [[ -n $STALL ]]; then sleep 10; fi
elif [[ $# -gt 1 ]]; then
    exec "$PYTHON" "$@"
else
    cat >/dev/null
fi""",
        )

    def launch(self, *args, **settings):
        env = dict.fromkeys(("VERL_SOURCE", "DATA_DIR", "MODEL_DIR", "PLUGIN_SOURCE"), str(self.root))
        env.update(PATH=f"{self.root}:{os.environ['PATH']}", PYTHON=sys.executable, RAY_NODE_IP="127.0.0.1")
        self.output = self.root / f"run-{len(list(self.root.glob('run-*')))}"
        env.update(OUTPUT_DIR=str(self.output), **settings)
        return subprocess.run(["bash", LAUNCHER, *args], env=env, text=True, capture_output=True, timeout=8)

    def test_presets(self):
        for hardware in ("ppu", "nvidia"):
            for backend in ("fsdp", "megatron"):
                for steps in ("100", "", "1740"):
                    with self.subTest(hardware=hardware, backend=backend, steps=steps):
                        result = self.launch(HARDWARE=hardware, TRAIN_BACKEND=backend, TRAIN_STEPS=steps)
                        self.assertEqual(result.returncode, 0, result.stderr)
                        args = (self.output / "args").read_text().splitlines()
                        self.assertIn("actor_rollout_ref.rollout.n=5", args)
                        self.assertIn("+data.apply_chat_template_kwargs.enable_thinking=True", args)
                        self.assertIn("+actor_rollout_ref.rollout.engine_kwargs.sglang.random_seed=42", args)
                        matched = steps == "100"
                        values = ("4", "0.6", "0.95", "20") if matched else ("5", "1.0", "1.0", "-1")
                        for key, value in zip(("n", "temperature", "top_p", "top_k"), values, strict=True):
                            self.assertIn(f"actor_rollout_ref.rollout.val_kwargs.{key}={value}", args)
                        self.assertIn("actor_rollout_ref.rollout.val_kwargs.do_sample=True", args)
                        timeout = "4h" if matched else "24h"
                        self.assertIn(f"run_timeout={timeout}", (self.output / "environment.txt").read_text())
                        self.assertEqual((self.output / "last_logged_step").read_text().strip(), "17")

    def test_overrides(self):
        result = self.launch("trainer.test_freq=10", TRAIN_STEPS="100", EVAL_PROTOCOL="long_horizon", RUN_TIMEOUT="6h")
        self.assertEqual(result.returncode, 0, result.stderr)
        args = (self.output / "args").read_text().splitlines()
        self.assertIn("actor_rollout_ref.rollout.val_kwargs.n=5", args)
        self.assertEqual(args[-1], "trainer.test_freq=10")
        self.assertIn("run_timeout=6h", (self.output / "environment.txt").read_text())

    def test_invalid_protocol(self):
        self.assertEqual(self.launch(EVAL_PROTOCOL="invalid").returncode, 2)
        self.assertFalse(self.output.exists())

    def test_timeout(self):
        result = self.launch(RUN_TIMEOUT="1s", STALL="yes")
        self.assertEqual(result.returncode, 124, result.stderr)
        self.assertEqual((self.output / "launcher_exit_status").read_text().strip(), "124")
        self.assertEqual((self.output / "last_logged_step").read_text().strip(), "17")
