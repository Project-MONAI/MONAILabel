# DGX Spark

Use the standard [pip installation](installation.md#python-package) or run from source:

```bash
./setup.sh
./setup.sh --check
uv run python examples/check_gpu.py
uv run monailabel --assistant-variant lightning
```

Setup prepares native QuPath, CVAT and OHIF. The model check runs tensor operations and a U-Net forward/backward pass. If PyTorch warns about GB10's compute capability, verify actual execution with this check and the [model execution checks](testing.md#native-viewers).

## Memory settings

The [coordinator's ARM64 serving fractions](coordinator.md#setup) do not cap total memory. Existing external services keep their own settings. Read that section before replacing a cached runtime.

## Native Slicer

The pinned Slicer release has no managed ARM64 binary. Build it explicitly:

```bash
uv run python examples/build_slicer_arm64.py
uv run monailabel --assistant-variant lightning
```

The default cache, `workspace/.cache/tools/slicer` under the folder the builder ran in, is found when the server uses that workspace. For another workspace or a custom `--cache-dir`, use the `MONAILABEL_SLICER_EXECUTABLE` export printed by the builder, or point that variable at an existing compatible installation.

Allow several hours and ample disk space for the first build. Cached build files allow resuming. Local launch needs the Ubuntu Qt 5 libraries installed by `setup.sh`; browser desktops supply them in the container. Extension Manager and self-updates are disabled; additional Slicer extensions need separate ARM64 builds.

## Remote access

For LAN access, follow [Securing a workspace](security.md#remote-access) and start the server with:

```bash
uv run monailabel --host 0.0.0.0 --https --port 8000 --assistant-variant lightning
```

## Verification coverage

Run the [model, browser and viewer checks](testing.md) on Spark, including the [LAN checks](testing.md#browser-desktops) with its local IPv4 address. Tests on another machine do not verify GB10; physical tablet/browser behavior needs device testing.
