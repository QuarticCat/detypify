# Detypify model pipeline

This directory contains the data conversion, symbol mapping, metadata, training,
and evaluation tools for Detypify.

## Requirements

- Python 3.13+
- [`uv`](https://docs.astral.sh/uv/)
- `curl` for downloading the source datasets

Sync the Python dependencies once, choosing the PyTorch extra for the machine
you are using:

```bash
uv sync --extra=cuda13  # or cpu, cuda12, rocm
```

The commands below use `uv run --no-sync` to preserve the selected PyTorch
environment. Run `uv sync --extra=<extra>` again after changing `pyproject.toml`
or `uv.lock`.

### AMD ROCm installation

> [!NOTE]
> A full ROCm installation is large. This project installs only the selected GPU
> target's device kernels to reduce download and disk usage.

Query the native GPU target:

```bash
env -u HSA_OVERRIDE_GFX_VERSION amdgpu-arch
```

In `pyproject.toml`, select a GPU/driver-compatible release via the `pytorch-rocm`
index URL. Set the device target consistently in:

- The `rocm-sdk-device-*` dependency.
- The `device-*` extra in `tool.uv.override-dependencies`.
- The `rocm-sdk-device-*` entry in `tool.uv.sources`.

Use the selected PyTorch build's required SDK version and keep the existing
SDK and `triton-rocm` source mappings.

> [!NOTE]
> **Radeon 680M:** the previously tested PyTorch ROCm 7.14 wheel lacks native gfx1035 support.
> This compatibility path has not been validated with the default ROCm 10.0 index.
> To reproduce the tested setup, select ROCm 7.14 in the index URL, set `gfx1030`
> in all three entries, and enable the compatibility override:

```bash
export HSA_OVERRIDE_GFX_VERSION=10.3.0
```

Install after configuration:

```bash
uv lock && uv sync --locked --extra=rocm
```

## Development

Run these commands from the repository root.

### 1. Download the source datasets

```bash
curl -fL --create-dirs \
  'https://drive.usercontent.google.com/download?id=0ByuYordD0JBRV01NM2pmNlpfNUE&export=download&authuser=0&confirm=t&resourcekey=0-CZHt-PBM7v0hty25FF5wsg' \
  -o build/data/detexify/detexify.sql.gz
curl -fL --create-dirs \
  'https://drive.usercontent.google.com/download?id=0ByuYordD0JBRU1Y3Q3VSNk9kdE0&export=download&authuser=0&confirm=t&resourcekey=0-V2m8tmPfD8eyNe4GGrhSxw' \
  -o build/data/detexify/symbols.json
curl -fL --create-dirs \
  'https://storage.googleapis.com/mathwriting_data/mathwriting-2024.tgz' \
  -o build/data/mathwriting/mathwriting-2024.tgz
```

### 2. Prepare the data and metadata

```bash
uv run --no-sync python/data.py prepare
```

`prepare` runs the three required steps in order:

1. Convert the raw datasets into `build/data/_converted/data.parquet`.
2. Generate the pinned Typst catalog at `build/data/_converted/typst_symbols.json`.
3. Apply the mapping and generate frontend metadata.

The Parquet file keeps the source name, original LaTeX label, and vector strokes.
The metadata files are:

```text
build/data/_metadata/infer.json
build/data/_metadata/contrib.json
```

The mapping combines:

```text
UnicodeIt 0.7.5
    + Typst symbol catalog
    + python/detypify/assets/tex_to_typ_sup.yaml
```

The supplementary table overrides automatic matches. A YAML `null` excludes
a LaTeX label whose glyph has no suitable entry in the pinned Typst catalog.

`infer.json` contains the trained class order. `contrib.json` contains all
Typst aliases for the contribution UI.

### 3. Inspect the converted data (optional)

```bash
uv run --no-sync python/data.py preview
```

Open <http://127.0.0.1:8000>. The preview renders vector strokes on demand and
does not create another dataset file.

### 4. Train a model

```bash
uv run --no-sync python/train.py
```

The default is `mobilenet_v5_035` (the project's [custom MobileNetV5](detypify/training/mobilenet_v5.py)
with RMSNorm, MSFA, and a 0.35 channel multiplier), 40 epochs, 224px input, and batch size 128.
Training creates deterministic train/test/validation Arrow caches and writes
the run under:

```text
build/train/mobilenet_v5_035/version_*/
```

Important outputs include:

```text
training_args.yaml
ckpts/best-*.ckpt
ckpts/last.ckpt
ckpts/best-*.onnx
events.out.tfevents.*
```

To train more than one model:

```bash
uv run --no-sync python/train.py \
  --models mobilenet_v5_035 \
  --models mobilenet_v5_050
```

For a GPU, use the matching extra and optionally enable CUDA-friendly mixed
precision, batch-size search, or compilation. See:

```bash
uv run --no-sync python/train.py --help
```

### 5. Evaluate an existing checkpoint

```bash
uv run --no-sync python/test.py \
  --ckpt-path build/train/mobilenet_v5_035/version_0/ckpts/last.ckpt
```

Evaluation logs are written under:

```text
build/train/_eval/existing_model/version_*/
```

The checkpoint must be evaluated with the same dataset selection and symbol
mapping used for training, because the sorted class order defines model output
indices.

MobileNetV5 checkpoints trained with BatchNorm cannot be loaded directly into the
RMSNorm architecture: BatchNorm biases and running-statistic buffers are no longer
present. Evaluate those checkpoints with the matching BatchNorm implementation.
