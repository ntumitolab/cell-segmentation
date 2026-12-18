import os
import cv2
import numpy as np
from tifffile import imwrite
import argparse
import aicsimageio
from aicsimageio.dimensions import Dimensions
from aicspylibczi import CziFile


import glob
from tqdm import tqdm

# Get Arguments
parser = argparse.ArgumentParser()
new_path = "/home/jackshih/Desktop/cell_images/20210118/processed/ins"
old_path = '/home/jackshih/Desktop/cell_images/2023-07-05'
parser.add_argument('--input_dir', default=new_path)
parser.add_argument('--output_dir', default='/home/jackshih/Desktop/cell_images/AC_16/bf=c2/czi')
parser.add_argument('--output_format', default='tif', choices=['png', 'tif', 'jpg'], help='Output format (png, tif, or jpg).')
args = parser.parse_args()

input_dir = args.input_dir
output_dir = args.output_dir
output_format = args.output_format

def convert_czi_to_image(input_file, output_dir, output_format):

    # Read czi file
    # image = aicsimageio.AICSImage(input_file)
    image = CziFile(input_file)
    # image = aicsimageio.imread("1.czi")
    # image = aicsimageio.AICSImage("1.czi")

    #image._dims = Dimensions("ZCTXY", np.shape(image))
    #print(np.shape(image))
    # image._dims = Dimensions("TCZXY", np.shape(image))
    # Sourse czi dimension check
    print(image.dims)
    print(image.get_dims_shape())
    image_dimensions = np.shape(image)
    print("czi_dimensions:", image.get_dims_shape()[0])  # TCZYX

    # Get the number of timepoints (T) in the czi file
    phase = max(image.get_dims_shape()[0]["H"])
    timepoints = max(image.get_dims_shape()[0]["T"])
    use_tp = timepoints > phase
    if not use_tp:
        timepoints = phase
    
    for t in tqdm(range(timepoints), desc="Processing timepoints", unit="T"):
        # Convert czi file to XYC 3 channels
        print("reading a slice of images")
        # img = image.get_image_data("TCZXY", T = t, C = 0)
        if use_tp:
            img, shp = image.read_image(T=t, C=0, Z=0)
        else:
            img, shp = image.read_image(H=t, C=0, Z=0)
        
        print("dim is", img.shape)
        # img0 = img0.astype(np.uint8)
        # cv2.imshow("img0", img0)
        # cv2.waitKey(0)

        # Ensure data type is uint8 (8-bit unsigned integer)
        img = img.astype(np.uint16)

        # check changed img dimensions
        img_dimension = np.shape(img)
        # delete null dimensions
        img = np.squeeze(img) 
        print("dim is", img.shape)
        # print(img_dimension) 
        print("converting to rgb")
        # Convert the image to sRGB color space explicitly, handle the color space problem
        #img_srgb = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        # Save the processed image to output directory
        filename = os.path.splitext(os.path.basename(input_file))[0]
        output_file = os.path.join(output_dir, f"{filename}_{t}.{output_format}")
        
        print("saving file")
        if output_format == 'png':
            # cv2.imwrite(output_file, img) # org
            cv2.imwrite(output_file, img_srgb) # after convert
        elif output_format == 'tif':
            imwrite(output_file, img)
        elif output_format == 'jpg':
            # cv2.imwrite(output_file, img, [cv2.IMWRITE_JPEG_QUALITY, 95]) # org
            cv2.imwrite(output_file, img_srgb, [cv2.IMWRITE_JPEG_QUALITY, 90]) # higher quality + after convert
        else:
            print("Error: Invalid output format. Only 'png', 'tif', and 'jpg' are supported.")

if __name__ == "__main__":

    # Check if the input and output directories exist
    if not os.path.exists(input_dir):
        print(f"Error: Input directory '{input_dir}' does not exist.")
        
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Get a list of all czi files in the input directory
    czi_files = glob.glob(os.path.join(input_dir, '*.czi'))

    # Process each czi file
    for czi_file in tqdm(czi_files, desc="Processing czi files", unit="file"):
        print(f"Processing: {czi_file}")
        convert_czi_to_image(czi_file, output_dir, output_format)


'''
# Reshape the czi file
reshaped_image = np.reshape(image, (image_dimensions[0], image_dimensions[3], image_dimensions[4], image_dimensions[1]))
cv2.imwrite("0.png", reshaped_image[0])

# Check reshape czi dimensions
reshaped_dimensions = np.shape(reshaped_image)
print("re_czi_dimensions:", reshaped_dimensions)
'''

# # save image
# for i in range(reshaped_dimensions[0]):
#     cv2.imwrite(f"image_{i}.png", reshaped_image[i])


# 將.czi轉換成.png檔案
# aicsimageio.imsave("path/to/save/your/output.png", image)

