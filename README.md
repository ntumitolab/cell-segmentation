# Cellular segmentation

Image Recognition and Cell Division Analysis using [cellpose](https://github.com/mouseland/cellpose)

## Usage

- Segmentation：Run `analyAC.py` for the cellpose GUI to segment the cells and fine-tune your model.

## Setup

This project uses [uv](https://docs.astral.sh/uv/) to manage the Python environment.

1. Install uv (see the [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/)):

   ```sh
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. Clone the repository and enter it:

   ```sh
   git clone <repository-url>
   cd cell-segmentation
   ```

3. Create the environment and install the dependencies pinned in `uv.lock`:

   ```sh
   uv sync
   ```

   This creates a `.venv/` folder with Python 3.12 and all required packages
   (numpy, pillow, opencv, matplotlib, pandas, scikit-image, skan).

## Running `analyAC.py`

### Prerequisites

1. Segment your images with cellpose. Each image `NAME.<ext>` must have a matching
   `NAME_seg.npy` file (`_merged_seg.npy` files are ignored).
2. Put the original images (`.tif`, `.tiff`, `.jpg`, `.jpeg` or `.png`) in one folder
   and the `_seg.npy` files in another (they can be the same folder).

### Run

```sh
uv run analyAC.py
```

The script asks for the following inputs:

| Prompt | Meaning |
| --- | --- |
| `Please enter the npy folder` | Folder containing the `*_seg.npy` files |
| `Please enter the tif folder` | Folder containing the original images |
| `cellborder(1) or mito(0)` | What kind of images to crop: `1` for cell border, `0` for mitochondria |
| `Please enter the pixel size (microns)` | Physical size of one pixel, e.g. `0.035` |
| Analysis mode (mito only) | `1` whole original images, `2` individual segmented cells, `3` all cells of each original image (default) |

### Output

Outputs are written next to the tif folder (in its parent directory):

- `cellborder_mask/` or `mito_mask/`: cropped single-cell images
- `<image>_measurements.csv`: per-cell shape measurements (area, perimeter, aspect ratio,
  solidity, eccentricity, circularity, ...)
- Mitochondria mode only:
  - `cell_to_original_mapping.csv`: maps each cell image to its original image
  - `mito_analysis_per_cell/`, `mito_analysis_segmented_cells/` or `mito_analysis_results/`
    (depending on the analysis mode): mitochondria statistics CSVs, masks and skeleton images
