import numpy as np
from PIL import Image, ImageDraw
import os
import cv2

# 指定.npy檔案的路徑
npy_folder = '/home/jackshih/Desktop/cell_images/new_kowt/train_set'
tif_folder = '/home/jackshih/Desktop/cell_images/new_kowt/mito_tif'

# 用于保存提取的细胞图像的新文件夹
output_folder = '/home/jackshih/Desktop/cell_images/new_kowt/mito_mask'

# 获取.npy文件夹中的所有.npy文件
npy_files = [f for f in os.listdir(npy_folder) if f.endswith('.npy')]

for npy_file in npy_files:
    npy_path = os.path.join(npy_folder, npy_file)
    tif_file = npy_file.replace('_seg.npy', '.tif')
    tif_path = os.path.join(tif_folder, tif_file)

    # 检查对应的.tif文件是否存在
    if not os.path.exists(tif_path):
        print(f"Error: Corresponding TIFF file not found for {npy_file}")
        continue

    # 读取.tif文件
    original_image = cv2.imread(tif_path)

    # 加载.npy文件
    data = np.load(npy_path, allow_pickle=True).item()

    # 检查加载的数据中是否包含'masks'和'colors'键
    if 'masks' in data and 'colors' in data:
        masks = data['masks']
        colors = data['colors']

        if len(masks) > 0 and len(colors) > 0:
            # 检查.npy文件的尺寸是否与原始图像相同
            if masks.shape != original_image.shape[:2]:
                # 如果不同，将.masks调整为与原始图像相同的尺寸
                masks = cv2.resize(masks, (original_image.shape[1], original_image.shape[0]), interpolation=cv2.INTER_NEAREST)

            # 创建一个新的灰度图像
            height, width = masks.shape
            new_img = Image.new('L', (width, height), color='white')  # 'L'代表灰度模式
            draw = ImageDraw.Draw(new_img)

            # 将每个mask的颜色信息绘制到图像上
            for i in range(len(colors)):
                mask = (masks == i)  # 这将创建一个布尔掩码，表示当前mask的位置
                grayscale_value = int(254 / (len(colors))) * i  # 为每个mask分配不同的灰度值，从0开始
                # 在灰度图像上绘制mask，颜色将根据颜色信息
                for y in range(height):
                    for x in range(width):
                        if mask[y, x]:
                            draw.point((x, y), fill=grayscale_value)  # 使用不同的灰度值

            # 将PIL Image转换为NumPy数组
            new_img_array = np.array(new_img)

            # 找到遮罩图中的所有不同标签
            unique_labels = np.unique(new_img_array)
            
            # 记录细胞编号
            cell_count = 0       
            
            # 循环处理每个标签
            for label in unique_labels:
                if label == 0:
                    continue  # 跳过背景标签

                # 创建一个只包含特定标签的遮罩图
                cell_mask = np.zeros_like(new_img_array)
                cell_mask[new_img_array == label] = 255

                # 使用遮罩图从原图中提取细胞
                cell_image = cv2.bitwise_and(original_image, original_image, mask=cell_mask)

                # 检测细胞的轮廓
                contours, _ = cv2.findContours(cell_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                # 获取细胞区域的边界框
                if len(contours) > 0:
                    x, y, w, h = cv2.boundingRect(contours[0])

                    # 保存提取的细胞图像
                    # 构建输出文件名
                    output_filename = os.path.join(output_folder, f'{os.path.splitext(npy_file)[0]}_{cell_count}.tif')
                    # 保存提取的细胞图像
                    cv2.imwrite(output_filename, cell_image[y:y + h, x:x + w])
                    print(f"Cell {cell_count} saved as {output_filename}")
                    # 细胞计数加1
                    cell_count += 1                
                
                else:
                    print(f"Error: No contour found for label {label}")

            print("Images extracted and processed successfully!")
        else:
            print("Error: 'masks' or 'colors' array is empty.")
    else:
        print("Error: 'masks' or 'colors' key not found in the loaded data.")
