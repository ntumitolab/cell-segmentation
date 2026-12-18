import numpy as np
from PIL import Image, ImageDraw
import os
import cv2
import csv

# assign path of folder
npy_folder = input("Please enter the npy folder:")
tif_folder = input("Please enter the tif folder:")

# save cropping images to new folder
cb_or_mito = input("What kind of images do you want to crop, cellborder(0), mito(1) or nucleus(2)?:")
if cb_or_mito == '0':
    output_folder = os.path.join(os.path.dirname(tif_folder), 'cellborder_mask')
elif cb_or_mito == '1':
    output_folder = os.path.join(os.path.dirname(tif_folder), 'mito_mask')
elif cb_or_mito == '2':
    output_folder = os.path.join(os.path.dirname(tif_folder), 'nucleus_mask')
else:
    print("Invalid number")
    exit()

if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# enter the pixel_size
pixel_size = float(input("Please enter the pixel size (microns):"))

# path of csv file
csv_filename = os.path.join(os.path.dirname(tif_folder), 'cell_measurements.csv')

# open the csv file and write the data
with open(csv_filename, mode='w', newline='') as csv_file:
    fieldnames = ['tif_file', 'cell_count', 'area (square microns)', 'perimeter (microns)', 'aspect_ratio', 'cell_length', 'axial_ratio', 'elongation_ratio', 'convex_hull_area', 'solidity', 'eccentricity', 'circularity']
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    writer.writeheader()

    # get all .npy files 
    npy_files = [f for f in os.listdir(npy_folder) if f.endswith('.npy')]

    for npy_file in npy_files:
        npy_path = os.path.join(npy_folder, npy_file)
        tif_file = npy_file.replace('_seg.npy', '.tif')
        tif_path = os.path.join(tif_folder, tif_file)

        # check the .tif files 
        if not os.path.exists(tif_path):
            print(f"Error: Corresponding TIFF file not found for {npy_file}")
            continue

        # read .tif files
        original_image = cv2.imread(tif_path)

        # load .npy files
        data = np.load(npy_path, allow_pickle=True).item()

        # check the loading data include masks and colors
        if 'masks' in data and 'colors' in data:
            masks = data['masks']
            colors = data['colors']

            # resize npy file to the original size
            if len(masks) > 0 and len(colors) > 0:
                if masks.shape != original_image.shape[:2]:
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


                        # Construct the output file name.
                        output_filename = os.path.join(output_folder, f'{os.path.splitext(npy_file)[0]}_{cell_count}.tif')
                        # Save the extracted cell images.
                        cv2.imwrite(output_filename, cell_image[y:y + h, x:x + w])
                        print(f"Cell {cell_count} saved as {output_filename}")

                        # calculate area
                        area = cv2.contourArea(contours[0]) * (pixel_size ** 2)
                        
                        # calculate perimeter
                        perimeter = cv2.arcLength(contours[0], True) * pixel_size
                        # calculate aspect ratio
                        rect = cv2.minAreaRect(contours[0])
                        (center, (width, height), angle) = rect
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

                        # write CSV file
                        writer.writerow({
                            'tif_file': os.path.basename(output_filename), 
                            'cell_count': cell_count, 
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

                print("Images extracted and processed successfully!")
            else:
                print("Error: 'masks' or 'colors' array is empty.")
        else:
            print("Error: 'masks' or 'colors' key not found in the loaded data.")

print(f"Cell measurements saved to {csv_filename}")
