# Cellular segmentation

Image Recognition and Cell Division Analysis using [cellpose](https://github.com/mouseland/cellpose) by Kevin Wu

## Data

Stored in the latest GitHub release

- extracted_single: cell image source
- out_old: cell image source (`L.7z`, `M.7z`, and `S.7z`)
- out_old_test: testing set
- out_old_test_gray: gray scale testing set

## Usage

- Segmentation: Run `cellpose_run.py` for the cellpose GUI to segment the cells and fine-tune your model.
- `dice_score_per_file.py` for the DICE score for the model.
- `extend.py` for image augmentation.
- `pca.py` to convert RGB into greyscale images.
- `cell_tracking_clean.py` to find masks of divided cells from the same origin (cell0, cell1, cell2, and cell3). `merge_fi.py` to merge these masks. `false_posit.py` to validate the merge.
- `train_densenet_13.py`, `train_unet.py`, `train_vit.py` yield three candidate models for cell division.
