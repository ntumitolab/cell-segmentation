# Cellular segmentation by Kevin Wu

Image Recognition and Cell Division Analysis of Zebrafish Embryonic Epidermal Cells using [cellpose](https://github.com/mouseland/cellpose)

## Data

- extracted_single：裡面有要進行cell division所需的圖片
- out_old：裡面所有的圖片
- out_old_test：裡面有testing時需要的圖片
- out_old_test_gray：裡面有gray scale testing時需要的圖片

## Usage

- 斑馬魚切割：使用cellpose_run.py開啟GUI界面,把細胞拉進去可以segment
- 使用cellpose_run.py開啟GUI介面seg,並且可以fine tune model,dice_score_per_file.py可以測試此 model的dice score,而extend.py可以augment,灰階轉換透過pca.py可以把RGB圖轉成灰階圖找非合成分割區域
- 灰階轉換：通過pca.py可以把RGB圖轉成灰階圖
- 找非合成分裂區域：使用cell_tracking_clean.py先把所有mask分為cell0, cell1, cell2, cell3,再用merge_fi.py把上一步驟mask merge起來,可以用false_posit.py去測試這個merge code效果好壞
- 從單顆細胞預測此細胞是屬於分裂幾次的預測：使用train_densenet_13.py,train_unet.py,trin_vit.py可以得到3個model
