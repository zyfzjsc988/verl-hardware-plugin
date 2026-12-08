# T-Head Zhenwu PPU installation

The [Dockerfile](../../../scripts/accelerators/ppu/docker/Dockerfile) layers the plugin
and pristine verl `v0.9.1` over a **prepared PPU SDK 2.1.0 runtime**, and
ensures that the vendor SGLang build has the PPU IPC barrier patch. It does not
provision drivers, build the SDK, or install CUDA extras from upstream PyPI.
Use Ubuntu 24.04 / Python 3.12 with the matching vendor runtime packages, Git,
and `pip`, `setuptools` and `wheel`. The recipe checks the native builds and
Megatron/SGLang versions used in the [8-PPU-ZW810E benchmark](benchmarks/qwen3_0_6b_gsm8k_grpo.md).
The validated 810E runtime pins live in
`scripts/accelerators/ppu/recipes/810E.env`.

## Prerequisites

- **Hardware:** T-Head Zhenwu PPU-ZW810E. The device check uses one PPU, the
  [quick start](quick_start.md) uses two, and the recorded benchmark uses eight
  96 GiB PPUs on one node. Other card models and multi-node configurations
  are not validated here.
- **Host:** a matching vendor driver and the device nodes assigned to the job.
  Use a prepared PPU SDK 2.1.0 runtime with PCCL. PyTorch exposes PCCL through
  the NCCL process-group API; do not replace the vendor builds with stock CUDA wheels.
- **Runtime:** Python 3.12, `torch==2.10.0+ppu2.1.0.cu130`,
  `sglang==0.5.12+ppu2.1.0.cu130`, and `sglang-kernel==0.4.2.post2+ppu2.1.0.cu130`
  for the 810E recipe. Keep the matching vendor Triton, Transformer Engine and
  FlashAttention builds.
  The recorded stack uses Megatron-Core `0.18.0` and Megatron-Bridge `0.5.2`;
  see the [Dockerfile](../../../scripts/accelerators/ppu/docker/Dockerfile) for
  the complete list of runtime versions it checks.

## Build the image

1. Set `PPU_BASE_IMAGE` to the tag or digest of your prepared SDK 2.1.0 image.
   Do not use the SDK 2.2.0 image from the previous patched recipe; it uses a
   different torch and native wheel stack.
2. If the base already has the vendor SGLang `0.5.12+ppu2.1.0.cu130` and
   `sglang-kernel` `0.4.2.post2+ppu2.1.0.cu130`, supply an empty wheel directory.
   Otherwise place both matching vendor wheels in the directory. The Dockerfile
   applies the IPC barrier to the original helper or retains the patch if the
   base already has the exact same one. The build checks the helper's SHA-256
   and rejects a shadowed package or an unrecognized helper.
3. From the root of the plugin checkout, build with Docker Buildx. The builder
   needs access to the base image and the upstream verl Git repository. A
   trusted Git mirror can be passed as `--build-arg VERL_GIT_URL=...`; it must
   have the same tag and commit. Do not put credentials in build arguments.

```bash
export PPU_BASE_IMAGE='<vendor-sdk-2.1.0-runtime-tag-or-digest>'
export PPU_WHEELHOUSE=/path/to/ppu-wheelhouse
mkdir -p "$PPU_WHEELHOUSE"

docker buildx build --load \
    --build-arg PPU_BASE_IMAGE="$PPU_BASE_IMAGE" \
    --build-arg VERL_GIT_URL="${VERL_GIT_URL:-https://github.com/verl-project/verl.git}" \
    --build-context ppu_wheels="$PPU_WHEELHOUSE" \
    --file scripts/accelerators/ppu/docker/Dockerfile \
    --tag verl-ppu-plugin:0.9.1-sdk2.1.0 .
```

The wheel context and the [SGLang source patch](../../../scripts/accelerators/ppu/docker/sglang-0001-weight-sync-ipc-barrier.patch)
are mounted only during build. Wheel artifacts, model weights, and training data
are not added to the image. The source patch changes only
SGLang's `srt/weight_sync/utils.py`, adding a tensor-parallel barrier after each
weight bucket. The recipe does not patch verl. At runtime the plugin reuses the
SGLang barrier without adding a second one and supplies the final `ipc_collect()`
on the verl side.

## Start the container

Run the image on a host with a compatible Zhenwu PPU driver. This example
maps one whole card for a smoke check. Replace `/dev/alixpu_ppu0` with the node
assigned to your job. For multiple cards, add one `--device` flag per allocated
PPU and keep the two common nodes. If your driver configuration requires
additional device nodes, pass those as well. Adjust `--shm-size` for your Ray
workload and host capacity.

```bash
docker run --rm -it --init --shm-size=16g \
    --device=/dev/alixpu \
    --device=/dev/alixpu_ctl \
    --device=/dev/alixpu_ppu0 \
    --entrypoint /bin/bash \
    verl-ppu-plugin:0.9.1-sdk2.1.0
```

For training, add read-only bind mounts for the staged checkpoint and Parquet
dataset (for example, `-v "$MODEL_DIR:/models/model:ro"` and
`-v "$DATA_DIR:/data/gsm8k:ro"` before the image name). The image already sets
`VERL_PLATFORM=ppu` and `VERL_USE_EXTERNAL_MODULES=verl_hardware_plugin`.

## Verify in the container

After startup, check device visibility and the SGLang source patch:

```bash
ppu-smi
python3 - <<'PY'
import torch
from sglang.srt.weight_sync.utils import update_weights
from verl.plugin.platform import get_platform

assert 'barrier' in update_weights.__code__.co_names, 'Missing SGLang IPC barrier'
platform = get_platform()
assert platform.vendor_name == 'thead', platform.vendor_name
assert torch.cuda.is_available() and torch.cuda.device_count() > 0
print(platform.vendor_name, torch.cuda.device_count(), torch.cuda.get_device_name(0))
PY
```

The recorded [Qwen3-0.6B eight-PPU benchmark](benchmarks/qwen3_0_6b_gsm8k_grpo.md)
used an existing vendor runtime, not an image built from this Dockerfile. No
benchmark has been run with this Dockerfile.

## Install into an existing PPU runtime

Use this path if your SDK and Python dependencies are already installed (for
example, from an internal package index). Set `VERL_GIT_URL` to an accessible
mirror in a restricted network, or skip the clone if `VERL_SOURCE` already
points to a clean checkout of the pinned revision. Neither editable install
resolves dependencies or contacts a package index.

```bash
export PLUGIN_SOURCE=/path/to/verl-hardware-plugin
export VERL_SOURCE=/opt/verl-v0.9.1
export VERL_GIT_URL=https://github.com/verl-project/verl.git  # or an accessible mirror
git clone --depth 1 --branch v0.9.1 "$VERL_GIT_URL" "$VERL_SOURCE"
test "$(git -C "$VERL_SOURCE" rev-parse HEAD)" = 1876b06d0a3e4e71e06230be10af14492ca8a75b &&
    python3 -m pip install --no-index --no-deps --no-build-isolation -e "$VERL_SOURCE" -e "$PLUGIN_SOURCE"
```

Apply the environment settings in the [user guide](README.md). The container
verification's `barrier` assertion is specific to the image: a stock vendor
helper is also supported in an existing runtime, where the plugin adds the
barrier when verl resolves the SGLang rollout adapter. Do not run `uv sync` in
this runtime.
