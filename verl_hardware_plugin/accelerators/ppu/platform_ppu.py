# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""The T-Head PPU runtime exposes PyTorch's CUDA interface."""

import os
import re
from contextlib import contextmanager
from functools import cache
from importlib.metadata import PackageNotFoundError, version

import torch

from verl.plugin.platform.platform_cuda import PlatformCUDA
from verl.plugin.platform.platform_manager import PlatformRegistry


def _has_ppu_suffix(version_string: str) -> bool:
    local_version = version_string.partition("+")[2]
    return bool(re.search(r"(?:^|[.])ppu\d+(?:[.]|$)", local_version, re.IGNORECASE))


@cache
def _torch_distribution_is_ppu() -> bool:
    # SDK 2.1 exposes a plain torch.__version__ and no torch.version.sail;
    # the PPU build tag is in the installed distribution metadata.
    try:
        return _has_ppu_suffix(version("torch"))
    except PackageNotFoundError:
        return False


def is_ppu_runtime() -> bool:
    """Identify vendor PyTorch builds, even in a Ray worker with no visible cards."""
    return (
        bool(getattr(torch.version, "sail", None)) or _has_ppu_suffix(torch.__version__) or _torch_distribution_is_ppu()
    )


@PlatformRegistry.register(platform="ppu")
class PlatformPPU(PlatformCUDA):
    """Use the CUDA device, IPC and Ray resource APIs with a PPU vendor key."""

    @property
    def vendor_name(self) -> str:
        return "thead"

    def is_platform_available(self, use_smi_check: bool = False) -> bool:
        # Built-in NVIDIA detection runs first and can match the SDK CUDA shim.
        # Set VERL_PLATFORM=ppu to select this backend in every process.
        return is_ppu_runtime() if use_smi_check else self.is_available()

    def is_available(self) -> bool:
        return is_ppu_runtime() and super().is_available()

    def communication_backend_name(self) -> str:
        # torch.distributed exposes PCCL through the NCCL process group API.
        return "nccl"

    def rollout_env_vars(self) -> dict[str, str]:
        return {
            **super().rollout_env_vars(),
            "NCCL_NVLS_ENABLE": os.environ.get("NCCL_NVLS_ENABLE", "0"),
        }

    @contextmanager
    def nvtx_range(self, msg: str):
        # NVIDIA profiling is not part of the PPU integration.
        yield

    def profiler_start(self) -> None:
        pass

    def profiler_stop(self) -> None:
        pass
