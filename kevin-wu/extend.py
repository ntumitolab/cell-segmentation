import os
import numpy as np
import tifffile as tiff
from albumentations import (
    HorizontalFlip, VerticalFlip, Rotate, RandomBrightnessContrast, Compose
)
import cv2
import random
import copy
# Folder settings
image_dir = "/home/kevinwu/Desktop/output_folder/out_600/"
mask_dir = "/home/kevinwu/Desktop/output_folder/out_600/"
aug_img_dir = "/home/kevinwu/Desktop/output_folder/out_600_extend/"
aug_mask_dir = "/home/kevinwu/Desktop/output_folder/out_600_extend/"
os.makedirs(aug_img_dir, exist_ok=True)
os.makedirs(aug_mask_dir, exist_ok=True)

# Define synchronized augmentation pipeline
augment = Compose([
    HorizontalFlip(p=0.5),
    VerticalFlip(p=0.5),
    Rotate(limit=90, p=0.5),
    RandomBrightnessContrast(p=0.3)
], additional_targets={'mask': 'mask'})  # Transform mask together with image

n_aug = 15  # Number of augmented images to generate per input image

# Run synchronized augmentation
for fname in os.listdir(image_dir):
    if fname.endswith(".tif") or fname.endswith(".tiff"):
        base_name = os.path.splitext(fname)[0]
        img_path = os.path.join(image_dir, fname)
        mask_path = os.path.join(mask_dir, f"{base_name}_seg.npy")
        if not os.path.exists(mask_path):
            print(f"[Skip] Mask not found: {mask_path}")
            continue
        # Load image and corresponding mask
        image = tiff.imread(img_path)
        seg_data = np.load(mask_path, allow_pickle=True).item() # Assume cellpose structure
        # for key, val in seg_data.items():
        #     print(f"{key} => {val}")


        mask = seg_data["masks"]
        
        if image.shape[:2] != mask.shape[:2]:
            print(f"[Shape mismatch] image: {image.shape}, mask: {mask.shape}, resizing automatically...")
            mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
        for i in range(n_aug):
            augmented = augment(image=image, mask=mask)
            
            aug_img = augmented['image']
            aug_mask = augmented['mask']
            # Save
            
            
            aug_name = f"{base_name}_aug{i+1}"
            
            
            tiff.imwrite(os.path.join(aug_img_dir, f"{aug_name}.tiff"), aug_img.astype(np.uint8))
            imge_path = os.path.join(aug_img_dir, f"{aug_name}.tiff")
            ima = tiff.imread(imge_path)
            
            seg_data['masks'] = aug_mask
            # if 'filename' in seg_data:
            #     del seg_data['filename']
            seg_data['filename'] = f"/home/kevinwu/Desktop/extracted_single/1to3/{aug_name}.tiff"

            # print(seg_data.keys())
            # for key, val in seg_data.items():
            #     print(f"{key} => {val}")
            
                
            np.save(os.path.join(aug_mask_dir, f"{aug_name}_seg.npy"), seg_data)
            # for k, v in seg_data.items():
            #     print(f"\n[{k}]")
            #     print(f"  type: {type(v)}")
            #     if isinstance(v, np.ndarray):
            #         print(f"  shape: {v.shape}, dtype: {v.dtype}")
            #         print(f"  sample values (first 10): {v.flat[:10]}")
            #     elif isinstance(v, (list, tuple)):
            #         print(f"  length: {len(v)}, first few values: {v[:5]}")
            #     else:
            #         print(f"  value: {v}")


print("Image and mask synchronized augmentation completed")

