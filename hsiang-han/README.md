# CZI to Image Converter

Converts `.czi` microscopy files to `.tif`, `.png`, or `.jpg` images using `czi_to_image.py`, with optional resizing.

## Setup

Follow the root [README.md](../README.md) to set up the `uv` environment first. `aicspylibczi` is not included in the root `pyproject.toml`, so either run the script with `--with aicspylibczi` (shown below) or add it with:

```sh
uv add aicspylibczi
```

## Usage

Run from the repository root:

```sh
uv run --with aicspylibczi hsiang-han/czi_to_image.py --input_dir <czi-folder> --output_dir <out-folder> [options]
```

### Options

| Argument | Default | Description |
| --- | --- | --- |
| `--input_dir` | *(required)* | Directory containing `.czi` files |
| `--output_dir` | *(required)* | Directory to save converted images |
| `--output_format` | `tif` | Output format: `tif`, `png`, or `jpg` |
| `--channel` | `0` | Channel index (`C`) to extract |
| `--z_slice` | `0` | Z-slice index (`Z`) to extract |
| `--timepoint` | *(all)* | Single timepoint/phase index (`T` or `H`) to extract; omit to export all |
| `--resize` | *(none)* | Optional target size: one int for square (`SIZE`) or two ints (`WIDTH HEIGHT`) |

### Examples

Export all timepoints (or phase frames `H` if larger than `T`) as 16-bit `.tif`:

```sh
uv run --with aicspylibczi hsiang-han/czi_to_image.py \
  --input_dir /path/to/czi \
  --output_dir /path/to/tif
```

Export a single timepoint and channel (e.g., `T=4, C=0`):

```sh
uv run --with aicspylibczi hsiang-han/czi_to_image.py \
  --input_dir /path/to/czi \
  --output_dir /path/to/tif \
  --timepoint 4 \
  --channel 0
```

Export as 16-bit `.png`, resized to `1024×1024`:

```sh
uv run --with aicspylibczi hsiang-han/czi_to_image.py \
  --input_dir /path/to/czi \
  --output_dir /path/to/png \
  --output_format png \
  --resize 1024
```

Export with a non-square resize (`WIDTH HEIGHT`):

```sh
uv run --with aicspylibczi hsiang-han/czi_to_image.py \
  --input_dir /path/to/czi \
  --output_dir /path/to/out \
  --resize 1280 960
```

## Output

- Files are named `<stem>_<t>.<format>`, where `<stem>` is the `.czi` filename without extension and `<t>` is the exported frame index (`0` for single-frame files without `T`/`H`).
- `tif` and `png` preserve 16-bit unsigned integer (`uint16`) pixel values.
- `jpg` is min-max normalized to 8-bit (`uint8`, quality 90).
- If both `T` and `H` exist, whichever axis has more frames is used. Missing `C` or `Z` axes are skipped automatically.
