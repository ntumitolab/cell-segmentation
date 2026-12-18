import os
import cv2


def resize_images(input_folder, output_folder, target_size=(1024, 1024)):
    """
    將資料夾內的所有圖片調整大小為指定大小。

    :param folder_path: 資料夾路徑
    :param target_size: 目標大小，預設為 (1000, 1000)
    """
    # 確保目標資料夾存在
    if not os.path.exists(input_folder):
        print(f"資料夾 '{input_folder}' 不存在。")
        return
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    # 遍歷資料夾中的所有文件
    for file_name in os.listdir(input_folder):
        # 檢查文件是否為圖片
        if file_name.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp', '.tif')):
            input_file_path = os.path.join(input_folder, file_name)
            output_file_path = os.path.join(output_folder, file_name)
            # 嘗試開啟圖片
            try:
                image = cv2.imread(input_file_path)
                # 調整大小
                resized_image = cv2.resize(image, target_size)                                                             
                # 保存調整後的圖片
                cv2.imwrite(output_file_path, resized_image)
                print(f"已調整大小並保存：{file_name}")
            except Exception as e:
                print(f"處理文件 '{file_name}' 時發生錯誤：{e}")

# 指定資料夾路徑
input_folder_path = '/home/jackshih/Desktop/cell_images/AC_16/original'
output_folder_path = '/home/jackshih/Desktop/cell_images/AC_16/resized'
# 調用函數，將資料夾內的所有圖片調整大小為1000x1000像素
resize_images(input_folder_path, output_folder_path)
