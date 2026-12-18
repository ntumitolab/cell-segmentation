# Mitochondrial segmentation by Ping-Yu and Shuan-Zhih

import numpy as np
from PIL import Image, ImageDraw
import os
import cv2
import csv

# assign path of folder
npy_folder = input("Please enter the npy folder:")
tif_folder = input("Please enter the tif folder:")

# save cropping images to new folder
cb_or_mito = input("What kind of images do you want to crop, cellborder(1) or mito(0)?:")
if cb_or_mito == '1':
    output_folder = os.path.join(os.path.dirname(tif_folder), 'cellborder_mask')
elif cb_or_mito == '0':
    output_folder = os.path.join(os.path.dirname(tif_folder), 'mito_mask')
else:
    print("Invalid number")
    exit()

if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# enter the pixel_size
pixel_size = float(input("Please enter the pixel size (microns):"))

# get all .npy files - 排除 merged_seg.npy 檔案，只處理原始分割檔案
npy_files = [f for f in os.listdir(npy_folder)
             if f.endswith('_seg.npy')
             and not f.endswith('_merged_seg.npy')]

print(f"Found {len(npy_files)} NPY segmentation files:")
for nf in npy_files:
    print(f"  - {nf}")

for npy_file in npy_files:
    npy_path = os.path.join(npy_folder, npy_file)

    # 尋找對應的圖片檔案 - 支援多種格式
    image_file = None
    image_path = None

    # 根據 NPY 檔案名稱生成可能的圖片檔案名稱
    base_name = npy_file.replace('_seg.npy', '')

    # 嘗試多種可能的圖片格式
    possible_extensions = ['.jpg', '.jpeg', '.tif', '.tiff', '.png', '.JPG', '.JPEG', '.TIF', '.TIFF', '.PNG']

    for ext in possible_extensions:
        candidate_file = base_name + ext
        candidate_path = os.path.join(tif_folder, candidate_file)
        if os.path.exists(candidate_path):
            image_file = candidate_file
            image_path = candidate_path
            break

    # check if image file exists
    if image_file is None or not os.path.exists(image_path):
        print(f"Error: Corresponding image file not found for {npy_file}")
        print(f"  Looking for: {base_name}.[jpg/jpeg/tif/tiff/png]")

        # 列出資料夾中的可用檔案供參考
        print(f"  Available image files in {tif_folder}:")
        available_files = [f for f in os.listdir(tif_folder)
                          if f.lower().endswith(('.jpg', '.jpeg', '.tif', '.tiff', '.png'))]
        for af in available_files[:5]:  # 只顯示前5個
            print(f"    - {af}")
        if len(available_files) > 5:
            print(f"    ... and {len(available_files) - 5} more files")
        continue

    print(f"Processing: {npy_file} -> {image_file}")
    tif_path = image_path  # 為了保持後續程式碼相容性

    # 為每個圖片建立對應的 CSV 檔案
    csv_filename = os.path.join(os.path.dirname(tif_folder), f'{os.path.splitext(image_file)[0]}_measurements.csv')

    # 開啟該圖片對應的 CSV 檔案
    with open(csv_filename, mode='w', newline='', encoding='utf-8') as csv_file:
        fieldnames = ['cell_id', 'tif_file', 'area (square microns)', 'perimeter (microns)', 'aspect_ratio', 'cell_length', 'axial_ratio', 'elongation_ratio', 'convex_hull_area', 'solidity', 'eccentricity', 'circularity']
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()

        print(f"\nProcessing {image_file} -> {os.path.basename(csv_filename)}")

        # read .tif files
        original_image = cv2.imread(tif_path, -1)

        # load .npy files
        data = np.load(npy_path, allow_pickle=True).item()

        # check the loading data include masks and colors
        if 'masks' in data and 'colors' in data:
            masks = data['masks']
            colors = data['colors']

            # resize npy file to the original size
            if len(masks) > 0 and len(colors) > 0:
                if masks.shape != original_image.shape:
                    masks = cv2.resize(masks, (original_image.shape[1], original_image.shape[0]), interpolation=cv2.INTER_NEAREST)

                # construct a new grayscale image
                height, width = masks.shape
                new_img = Image.new('L', (width, height), color='white')  # 'L'代表灰度模式
                draw = ImageDraw.Draw(new_img)

                # draw different colors to all masks of image
                for i in range(len(colors)):
                    mask = (masks == i)
                    grayscale_value = int(254 / (len(colors))) * i
                    for y in range(height):
                        for x in range(width):
                            if mask[y, x]:
                                draw.point((x, y), fill=grayscale_value)

                #  PIL image transfer to NumPy array
                new_img_array = np.array(new_img)

                # find all different labels in mask img
                unique_labels = np.unique(new_img_array)

                cell_count = 0

                # maximum acceptable perimeter/area ratio
                #max_perimeter_area_ratio = 0.5

                for label in unique_labels:
                    if label == 0:
                        continue  # skip the background label

                    # Create a mask image that contains only specific labels.
                    cell_mask = np.zeros_like(new_img_array)
                    cell_mask[new_img_array == label] = 255

                    # Use the mask image to extract cells from the original image.
                    cell_image = cv2.bitwise_and(original_image, original_image, mask=cell_mask)

                    # Detect the contours of the cells.
                    contours, _ = cv2.findContours(cell_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                    # Obtain the bounding box of the cell regions.
                    if len(contours) > 0:
                        x, y, w, h = cv2.boundingRect(contours[0])

                        # Check if the width or height is zero
                        #if w == 0 or h == 0:
                        #    print(f"Skipped label {label}: width or height is zero (w={w}, h={h})")
                         #   continue

                        # Construct the output file name.
                        #output_filename = os.path.join(output_folder, f'{os.path.splitext(npy_file)[0]}_{cell_count}.tif')
                        # Save the extracted cell images.
                        #cv2.imwrite(output_filename, cell_image[y:y + h, x:x + w])
                        #print(f"Cell {cell_count} saved as {output_filename}")

                        # calculate area
                        area = cv2.contourArea(contours[0]) * (pixel_size ** 2)

                        if area <= 400 * (pixel_size ** 2):
                            print(f"skipped label {label}: the mask is too small (area = {area})")
                            continue

                        # calculate perimeter
                        perimeter = cv2.arcLength(contours[0], True) * pixel_size

                        # calculate aspect ratio
                        rect = cv2.minAreaRect(contours[0])
                        (center, (width, height), angle) = rect

                        # Check if the width or height from the minAreaRect is zero
                        if width == 0 or height == 0:
                            print(f"Skipped label {label}: minAreaRect width or height is zero (width={width}, height={height})")
                            continue

                        # calculate aspect ratio
                        aspect_ratio = float(width) / height if width > height else float(height) / width

                    # cell length
                        cell_length = max(width, height) * pixel_size

                        # axial ratio
                        axial_ratio = max(width, height) / min(width, height)

                        # elongation ratio
                        elongation_ratio = min(width, height) / max(width, height)

                        # CH area
                        hull = cv2.convexHull(contours[0])
                        convex_hull_area = cv2.contourArea(hull) * (pixel_size ** 2)

                        # solidity
                        solidity = area / convex_hull_area

                        # eccentricity
                        if len(contours[0]) >= 5:
                            ellipse = cv2.fitEllipse(contours[0])
                            (center, axes, orientation) = ellipse
                            majoraxis_length = max(axes)
                            minoraxis_length = min(axes)
                            eccentricity = np.sqrt(1 - (minoraxis_length / majoraxis_length) ** 2)
                        else:
                            eccentricity = 0

                        # circularity
                        circularity = 4 * np.pi * area / (perimeter ** 2)

                        # Skip masks with very high perimeter-to-area ratios
                        #perimeter_area_ratio = perimeter / area
                        #if perimeter_area_ratio > max_perimeter_area_ratio:
                        #    print(f"Skipped label {label}: perimeter-to-area ratio {perimeter_area_ratio} is too low")
                        #    continue

                        # Construct the output file name.
                        output_filename = os.path.join(output_folder, f'{os.path.splitext(npy_file)[0]}_{cell_count}.tif')

                        # Save the extracted cell images.
                        cv2.imwrite(output_filename, cell_image[y:y + h, x:x + w])
                        print(f"Cell {cell_count} saved as {output_filename}")


                        # write CSV file
                        writer.writerow({
                            'cell_id': cell_count,
                            'tif_file': os.path.basename(output_filename),
                            'area (square microns)': area,
                            'perimeter (microns)': perimeter,
                            'aspect_ratio': aspect_ratio,
                            'cell_length': cell_length,
                            'axial_ratio': axial_ratio,
                            'elongation_ratio': elongation_ratio,
                            'convex_hull_area': convex_hull_area,
                            'solidity': solidity,
                            'eccentricity': eccentricity,
                            'circularity': circularity
                        })

                        cell_count += 1

                    else:
                        print(f"Error: No contour found for label {label}")

                print(f"Images extracted and processed successfully for {image_file}!")
                print(f"Cell measurements saved to {csv_filename}")

            else:
                print("Error: 'masks' or 'colors' array is empty.")
        else:
            print("Error: 'masks' or 'colors' key not found in the loaded data.")

print("All images processed successfully!")

import cv2
import numpy as np
from matplotlib import pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable


import os
import csv
from itertools import zip_longest
from scipy import ndimage
import pandas as pd
from skimage import morphology
import scipy.ndimage as ndi
from skimage import img_as_ubyte
from skimage.exposure import adjust_sigmoid
from skimage.morphology import skeletonize

from skan import Skeleton, summarize
from skan import draw
import math
from scipy import stats
import seaborn as sns

if cb_or_mito == '0':
    def create_cell_to_original_mapping():
        """建立分割細胞圖片與原始圖片的對應關係"""
        mapping_file = os.path.join(os.path.dirname(tif_folder), 'cell_to_original_mapping.csv')

        print(f"\n建立細胞圖片與原始圖片的對應關係...")
        print(f"搜尋資料夾: {output_folder}")
        print(f"對應關係儲存至: {mapping_file}")

        # 收集所有分割出的細胞圖片
        cell_files = []
        for file in os.listdir(output_folder):
            if file.lower().endswith(('.tif', '.tiff')):
                cell_files.append(file)

        print(f"找到 {len(cell_files)} 個細胞圖片")

        # 建立對應關係
        mapping_data = []

        for cell_file in cell_files:
            # 從細胞檔名解析原始檔名
            # 例如: "0724 AC16 DOX 1-1.czi (RGB)_seg_0.tif" -> "0724 AC16 DOX 1-1.czi (RGB)"

            # 移除檔案副檔名
            base_name = os.path.splitext(cell_file)[0]

            # 移除細胞編號後綴 (例如 "_0", "_1", "_2" 等)
            import re
            # 匹配模式: 以 "_數字" 結尾
            original_base = re.sub(r'_\d+$', '', base_name)

            # 如果還包含 "_seg"，也要移除
            original_base = original_base.replace('_seg', '')

            # 尋找對應的原始圖片
            original_image = None
            possible_extensions = ['.jpg', '.jpeg', '.tif', '.tiff', '.png', '.JPG', '.JPEG', '.TIF', '.TIFF', '.PNG']

            for ext in possible_extensions:
                candidate_original = original_base + ext
                original_path = os.path.join(tif_folder, candidate_original)
                if os.path.exists(original_path):
                    original_image = candidate_original
                    break

            if original_image is None:
                print(f"警告: 找不到 {cell_file} 對應的原始圖片")
                original_image = "NOT_FOUND"

            mapping_data.append({
                'Cell_Image': cell_file,
                'Original_Image': original_image,
                'Cell_Base_Name': base_name,
                'Original_Base_Name': original_base
            })

        # 儲存對應關係到 CSV
        import pandas as pd
        df_mapping = pd.DataFrame(mapping_data)
        df_mapping.to_csv(mapping_file, index=False)

        print(f"對應關係已儲存至: {mapping_file}")
        print(f"共建立 {len(mapping_data)} 個對應關係")

        # 顯示統計資訊
        found_count = len([m for m in mapping_data if m['Original_Image'] != 'NOT_FOUND'])
        print(f"成功配對: {found_count}/{len(mapping_data)}")

        if found_count < len(mapping_data):
            not_found = [m['Cell_Image'] for m in mapping_data if m['Original_Image'] == 'NOT_FOUND']
            print(f"未配對的細胞圖片: {not_found[:5]}{'...' if len(not_found) > 5 else ''}")

        return df_mapping

    # 先建立對應關係
    mapping_df = create_cell_to_original_mapping()

    def list_dir_images(path, list_to_read, list_to_save, list_of_name):
        for file in os.listdir(path):
            file_path = os.path.join(path, file)
            # 支援多種圖片格式
            if os.path.splitext(file_path)[1].lower() in ['.tif', '.tiff', '.jpg', '.jpeg', '.png']:
                list_to_read.append(file_path)
                list_to_save.append((os.path.splitext(file_path)[0] + ' mask.png'))
                # 取得檔案名稱（不含副檔名）
                base_name = os.path.splitext(os.path.basename(file_path))[0]
                list_of_name.append(base_name)
        return list_to_read, list_to_save, list_of_name

    def particle_skeleton_analysis(img2, binary2, skeleton_path, skeleton_mito_path):

        #pixel_size = 0.035 ### micro meters
        #pixel_size = float(input("Please enter the pixel size(microns):"))

        ###### Particle Analysis ######
        ###----------- total mito counts -----------###
        cnts, hier = cv2.findContours(binary2.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        total_mito_counts = len(cnts)

        ###----------- total mito area -----------###
        total_mito_area = len(list(np.where(binary2 == 255)[0])) * pixel_size * pixel_size

        ###----------- average mito arepPPa -----------###
        aver_mito_area = total_mito_area / total_mito_counts

        ###----------- average mito perimeter -----------###
        cnts_pier, hier_pier = cv2.findContours(binary2.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        perimeter_list = [(cv2.arcLength(c, True) * pixel_size) for c in cnts_pier]
        aver_mito_perimeter = sum(perimeter_list) / len(perimeter_list)

        ###----------- average mito solidity -----------###

        imgg = np.zeros(np.shape(binary2))
        for c in cnts:
            cv2.fillPoly(imgg, pts =[c], color=(255,255,255))

        solidity_list = []
        area_list = []
        for c in cnts:
            imgg = np.zeros(np.shape(binary2))
            cv2.fillPoly(imgg, pts =[c], color=(255,255,255))
            imgg = np.uint8(imgg)
            mito_area = len(list(np.where((binary2 == 255)&(imgg==255))[0]))

            hull = cv2.convexHull(c)
            imgg_convex = np.zeros(np.shape(binary2))
            cv2.fillPoly(imgg_convex, pts =[hull], color=(255,255,255))
            imgg_convex = np.uint8(imgg_convex)

            convexhull_area = len(list(np.where(imgg_convex == 255)[0])) #M['m00']
            if (convexhull_area!=0):
                solidity_list.append((mito_area / convexhull_area))

            area_list.append(mito_area * pixel_size * pixel_size)
        aver_mito_solidity = sum(solidity_list) / len(solidity_list)

        ###----------- max mito area/total mito area -----------###
        max_total = max(area_list) / total_mito_area

        ###### Skeleton Analysis ######
        binary3 = binary2.copy()
        binary3[np.where(binary3 == 255)] = 1

        skeleton = skeletonize(binary3)
        branch_data = summarize(Skeleton(skeleton))

        ###----------- Branches num./len. per mito -----------###
        branch_len = list(branch_data['branch-distance'])
        branches_num_per_mito = len(branch_len) / total_mito_counts
        branches_len_per_mito = sum(branch_len) * pixel_size / total_mito_counts

        ###----------- Average node degrees -----------###

        node_id_src = list(branch_data['node-id-src'])
        node_id_dst = list(branch_data['node-id-dst'])
        node_id_cnts = node_id_src + node_id_dst

        count_each = np.array([node_id_cnts.count(i) for i in node_id_cnts])
        degree_unique = list(count_each[list(np.unique(node_id_cnts, return_index=True)[1])])

        aver_node_degree = sum(degree_unique) / len(degree_unique)

        ###### Visualize Skeleton ######
        plt.imsave(skeleton_path, skeleton, cmap='gray')

        fig, ax = plt.subplots()
        draw.overlay_skeleton_2d(img2, skeleton, dilate=1, axes=ax)
        plt.savefig(skeleton_mito_path, dpi=500, transparent=True)

        return(total_mito_counts, total_mito_area, aver_mito_area, aver_mito_perimeter, aver_mito_solidity, max_total, branches_num_per_mito, branches_len_per_mito, aver_node_degree)


    def binary_mitochondria_per_cell_from_original():
        """對每張原始圖片中的每個細胞進行粒線體分析，每個細胞一行資料"""
        summary_dir = os.path.join(os.path.dirname(tif_folder), 'mito_analysis_per_cell/')
        if not os.path.isdir(summary_dir):
            os.makedirs(summary_dir)

        print(f"\n開始對原始圖片中的每個細胞進行粒線體分析...")
        print(f"使用分割細胞圖片: {output_folder}")
        print(f"結果儲存至: {summary_dir}")

        # 載入對應關係
        mapping_file = os.path.join(os.path.dirname(tif_folder), 'cell_to_original_mapping.csv')
        if os.path.exists(mapping_file):
            mapping_df = pd.read_csv(mapping_file)
            print(f"載入對應關係檔案: {mapping_file}")
        else:
            print("錯誤: 找不到對應關係檔案")
            return

        # 按原始圖片分組
        original_images = mapping_df['Original_Image'].unique()

        for original_img in original_images:
            if original_img == 'NOT_FOUND':
                continue

            print(f"\n處理原始圖片: {original_img}")

            # 獲取該原始圖片對應的所有細胞
            cells_for_this_image = mapping_df[mapping_df['Original_Image'] == original_img]

            # 為該原始圖片建立 CSV 檔案
            base_filename = os.path.splitext(original_img)[0]
            csv_filename = os.path.join(summary_dir, f'{base_filename}_cells_mito_analysis.csv')

            # 建立 DataFrame 來儲存該圖片所有細胞的資料
            df_results = pd.DataFrame(columns=[
                'Cell_Image', 'Original_Image', 'Cell_ID',
                'Total_Counts_of_Mitochondria', 'Total_Mitochondrial_Area',
                'Average_Mitochondrial_Area', 'Average_Mitochondrial_Perimeter',
                'Average_Mitochondrial_Solidity', 'Max_Mitochondrial_Area_Ratio',
                'Branch_Number_per_Mitochondria', 'Branch_Length_per_Mitochondria',
                'Average_Node_Degree'
            ])

            cell_count = 0

            # 處理該圖片的每個細胞
            for _, row in cells_for_this_image.iterrows():
                cell_filename = row['Cell_Image']
                cell_path = os.path.join(output_folder, cell_filename)

                if not os.path.exists(cell_path):
                    print(f"  跳過: {cell_filename} (檔案不存在)")
                    continue

                print(f"  分析細胞: {cell_filename}")

                try:
                    # 讀取細胞圖片
                    img = cv2.imread(cell_path, 0)

                    if img is None or img.size == 0:
                        print(f"    跳過: 無法載入圖片")
                        continue

                    # Apply Gaussian filter
                    img = cv2.GaussianBlur(img, (7, 7), 0)

                    # 檢查非零像素
                    non_zero_pixels = img[img > 0].flatten()
                    if non_zero_pixels.size == 0:
                        print(f"    跳過: 沒有非零像素")
                        continue

                    # 進行粒線體分析
                    background = np.argmax(np.bincount(list(img[img > 0].flatten())))
                    ret, thresh = cv2.threshold(img[img > background], 0, 255, cv2.THRESH_OTSU)
                    img2 = adjust_sigmoid(img, (ret / 255) + 0.04, 7)
                    img2 = np.uint8(img2)
                    ret2, binary2 = cv2.threshold(img2, 0, 255, cv2.THRESH_OTSU)

                    # 生成骨架圖檔名
                    cell_base = os.path.splitext(cell_filename)[0]
                    skeleton_path = os.path.join(summary_dir, f'{cell_base}_skeleton.png')
                    skeleton_mito_path = os.path.join(summary_dir, f'{cell_base}_skeleton_mito.png')

                    # 分析該細胞的粒線體資料
                    mito_results = particle_skeleton_analysis(img2, binary2, skeleton_path, skeleton_mito_path)

                    # 添加到結果 DataFrame
                    new_row = pd.DataFrame({
                        'Cell_Image': [cell_filename],
                        'Original_Image': [original_img],
                        'Cell_ID': [cell_count],
                        'Total_Counts_of_Mitochondria': [mito_results[0]],
                        'Total_Mitochondrial_Area': [mito_results[1]],
                        'Average_Mitochondrial_Area': [mito_results[2]],
                        'Average_Mitochondrial_Perimeter': [mito_results[3]],
                        'Average_Mitochondrial_Solidity': [mito_results[4]],
                        'Max_Mitochondrial_Area_Ratio': [mito_results[5]],
                        'Branch_Number_per_Mitochondria': [mito_results[6]],
                        'Branch_Length_per_Mitochondria': [mito_results[7]],
                        'Average_Node_Degree': [mito_results[8]]
                    })

                    df_results = pd.concat([df_results, new_row], ignore_index=True)

                    # 儲存細胞遮罩圖
                    plt.imsave(os.path.join(summary_dir, f'{cell_base}_mask.png'), binary2, cmap="gray", vmax=255, vmin=0)

                    cell_count += 1
                    print(f"    完成: 細胞 {cell_count}")

                except Exception as e:
                    print(f"    錯誤: {e}")
                    continue

            # 儲存該原始圖片的 CSV 檔案
            if len(df_results) > 0:
                df_results.to_csv(csv_filename, index=False)
                print(f"  儲存 CSV: {csv_filename} ({len(df_results)} 個細胞)")
            else:
                print(f"  警告: {original_img} 沒有成功分析的細胞")

        print("\n所有原始圖片的細胞粒線體分析完成!")

    def binary_mitochondria_original_images():
        # 直接處理原始圖片檔案，而不是分割後的細胞圖片
        summary_dir = os.path.join(os.path.dirname(tif_folder), 'mito_analysis_results/')
        if not os.path.isdir(summary_dir):
            os.makedirs(summary_dir)

        print(f"\n開始對原始圖片進行粒線體分析...")
        print(f"處理資料夾: {tif_folder}")
        print(f"結果儲存至: {summary_dir}")

        # 直接處理原始圖片資料夾中的檔案
        for filename in os.listdir(tif_folder):
            # 支援多種圖片格式
            if filename.lower().endswith(('.tif', '.tiff', '.jpg', '.jpeg', '.png')):
                # 為每張圖片建立個別的 CSV 檔案
                base_filename = os.path.splitext(filename)[0]
                csv_filename = os.path.join(summary_dir, f'{base_filename}_mito_analysis.csv')

                print(f"Processing mitochondria analysis for: {filename}")

                # 建立該圖片的 DataFrame
                df = pd.DataFrame(columns=['Image_Name', 'Total_Counts_of_Mitochondria', 'Total_Mitochondrial_Area', 'Average_Mitochondrial_Area', 'Average_Mitochondrial_Perimeter', 'Average_Mitochondrial_Solidity',
                            'Max_Mitochondrial_Area_Total_Mitochondrial_Area', 'Branch_Number_per_Mitochondria', 'Branch_Length_per_Mitochondria', 'Average_Node_Degree'])

                file_path = os.path.join(tif_folder, filename)
                img = cv2.imread(file_path, 0)
                # Apply Gaussian filter
                img = cv2.GaussianBlur(img, (7, 7), 0)

                # 检查图像是否成功加载
                if img is None or img.size == 0:
                    print(f"Skipping {filename}: Image could not be loaded or is empty.")
                    continue  # 跳过该图像，处理下一个

                # 检查非零像素
                non_zero_pixels = img[img > 0].flatten()
                if non_zero_pixels.size == 0:
                    print(f"Skipping {filename}: No non-zero pixels found.")
                    continue  # 跳过该图像，处理下一个

                try:
                    background = np.argmax(np.bincount(list(img[img > 0].flatten())))
                    ret, thresh = cv2.threshold(img[img > background], 0, 255, cv2.THRESH_OTSU)
                    img2 = adjust_sigmoid(img, (ret / 255) + 0.04, 7)
                    img2 = np.uint8(img2)
                    ret2, binary2 = cv2.threshold(img2, 0, 255, cv2.THRESH_OTSU)

                    skeleton_path = os.path.join(summary_dir, base_filename + ' skeleton.png')
                    skeleton_mito_path = os.path.join(summary_dir, base_filename + ' skeleton mito.png')

                    # 分析該圖片的粒線體資料
                    mito_results = particle_skeleton_analysis(img2, binary2, skeleton_path, skeleton_mito_path)
                    df.loc[len(df)] = [base_filename] + list(mito_results)

                    # 儲存該圖片的 CSV 檔案
                    df = df.set_index('Image_Name')
                    df.to_csv(csv_filename)
                    print(f"Mitochondria analysis saved to {csv_filename}")

                    # 修改保存路径为 summary_dir 下
                    plt.imsave(os.path.join(summary_dir, base_filename + ' mask.png'), binary2, cmap="gray", vmax=255, vmin=0)

                except Exception as e:
                    print(f"Error processing {filename}: {e}")
                    continue

        print("All mitochondria analysis completed!")

    def binary_mitochondria_segmented_cells():
        # 處理分割後的細胞圖片
        summary_dir = os.path.join(os.path.dirname(tif_folder), 'mito_analysis_segmented_cells/')
        if not os.path.isdir(summary_dir):
            os.makedirs(summary_dir)

        print(f"\n開始對分割細胞進行粒線體分析...")
        print(f"處理資料夾: {output_folder}")
        print(f"結果儲存至: {summary_dir}")

        # 載入對應關係
        mapping_file = os.path.join(os.path.dirname(tif_folder), 'cell_to_original_mapping.csv')
        if os.path.exists(mapping_file):
            mapping_df = pd.read_csv(mapping_file)
            print(f"載入對應關係檔案: {mapping_file}")
        else:
            print("警告: 找不到對應關係檔案，將使用檔案名稱推測")
            mapping_df = None

        # 處理分割後的細胞圖片
        cell_files = [f for f in os.listdir(output_folder) if f.lower().endswith(('.tif', '.tiff'))]

        for filename in cell_files:
            # 為每張細胞圖片建立個別的 CSV 檔案
            base_filename = os.path.splitext(filename)[0]
            csv_filename = os.path.join(summary_dir, f'{base_filename}_mito_analysis.csv')

            print(f"Processing mitochondria analysis for cell: {filename}")

            # 找出對應的原始圖片
            original_image = "Unknown"
            if mapping_df is not None:
                match = mapping_df[mapping_df['Cell_Image'] == filename]
                if not match.empty:
                    original_image = match.iloc[0]['Original_Image']

            # 建立該細胞的 DataFrame
            df = pd.DataFrame(columns=['Cell_Image', 'Original_Image', 'Total Counts of Mitochondria', 'Total Mitochondrial Area', 'Average Mitochondrial Area', 'Average Mitochondrial Perimeter', 'Average Mitochondrial Solidity',
                        'Max Mitochondrial Area/Total Mitochondrial Area', 'Branch Number per Mitochondria', 'Branch Length per Mitochondria', 'Average Node Degree'])

            file_path = os.path.join(output_folder, filename)
            img = cv2.imread(file_path, 0)

            if img is None or img.size == 0:
                print(f"Skipping {filename}: Image could not be loaded or is empty.")
                continue

            # Apply Gaussian filter
            img = cv2.GaussianBlur(img, (7, 7), 0)

            # 检查非零像素
            non_zero_pixels = img[img > 0].flatten()
            if non_zero_pixels.size == 0:
                print(f"Skipping {filename}: No non-zero pixels found.")
                continue

            try:
                background = np.argmax(np.bincount(list(img[img > 0].flatten())))
                ret, thresh = cv2.threshold(img[img > background], 0, 255, cv2.THRESH_OTSU)
                img2 = adjust_sigmoid(img, (ret / 255) + 0.04, 7)
                img2 = np.uint8(img2)
                ret2, binary2 = cv2.threshold(img2, 0, 255, cv2.THRESH_OTSU)

                skeleton_path = os.path.join(summary_dir, base_filename + ' skeleton.png')
                skeleton_mito_path = os.path.join(summary_dir, base_filename + ' skeleton mito.png')

                # 分析該細胞的粒線體資料
                mito_results = particle_skeleton_analysis(img2, binary2, skeleton_path, skeleton_mito_path)
                df.loc[len(df)] = [filename, original_image] + list(mito_results)

                # 儲存該細胞的 CSV 檔案
                df = df.set_index('Cell_Image')
                df.to_csv(csv_filename)
                print(f"Cell mitochondria analysis saved to {csv_filename}")

                # 儲存遮罩圖
                plt.imsave(os.path.join(summary_dir, base_filename + ' mask.png'), binary2, cmap="gray", vmax=255, vmin=0)

            except Exception as e:
                print(f"Error processing {filename}: {e}")
                continue

        print("All cell mitochondria analysis completed!")

    # 讓用戶選擇分析模式
    analysis_mode = input("選擇粒線體分析模式 - 原始圖片整張(1), 分割細胞個別(2), 或 每張原始圖片的所有細胞(3): ")

    if analysis_mode == '1':
        # 整張原始圖片分析
        binary_mitochondria_original_images()
    elif analysis_mode == '2':
        # 個別細胞分析
        binary_mitochondria_segmented_cells()
    elif analysis_mode == '3':
        # 每張原始圖片的所有細胞分析
        binary_mitochondria_per_cell_from_original()
    else:
        print("無效的選擇，預設使用模式 3")
        binary_mitochondria_per_cell_from_original()
else:
    exit()
