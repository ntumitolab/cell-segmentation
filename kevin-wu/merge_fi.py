import os
import numpy as np
from skimage import io as sk_io
from cellpose import utils
from seg_generate import merge_similar_rgb
import matplotlib.pyplot as plt
import copy
def main():
    # === 1. Prompt user for paths at runtime ===
    # default_in = '/home/kevinwu/Desktop/merge/out/00'
    # default_out = '/home/kevinwu/Desktop/merge/out/00'
    
    input_folder = input(f"Enter input folder path: ")
    # if not input_folder.strip():
    #     input_folder = default_in  # Use default if nothing entered
    
    output_folder = input(f"Enter output folder path: ")
    # if not output_folder.strip():
    #     output_folder = default_out
    
    # Other configurable parameters (e.g., merge threshold, debug_mode, loop range, etc.)
    merge_threshold = 8
    # merge_threshold = 0.1
    debug_mode = False
    start_index = 1
    end_index = 421
    texture_thresh = 0.6
    # === 2. Ensure output folder exists ===
    os.makedirs(output_folder, exist_ok=True)
    
    # === 3. Run batch processing ===
    for i in range(start_index, end_index + 1):
        # Process both P and A
        for suffix in ['P', 'A']:
            base_name = f"fish_{i}_{suffix}"

            seg_file_path = os.path.join(input_folder, f"{base_name}_seg.npy")
            rgb_file_path = os.path.join(input_folder, f"{base_name}.tiff")

            # Check if files exist
            if not os.path.exists(seg_file_path) or not os.path.exists(rgb_file_path):
                print(f"Files for {base_name} do not exist, skipping...")
                continue

            # Try loading segmentation result
            try:
                seg_data = np.load(seg_file_path, allow_pickle=True).item()
                print(f"{base_name}_seg.npy segmentation data loaded successfully!")
            except Exception as e:
                print(f"Failed to load segmentation data from {base_name}_seg.npy: {e}")
                continue

            # Try loading corresponding RGB image
            try:
                rgb_img = sk_io.imread(rgb_file_path)
                print(f"{base_name}.tiff image loaded successfully!")
            except Exception as e:
                print(f"Failed to load image {base_name}.tiff: {e}")
                continue
            # Convert grayscale image to 3-channel
            if len(rgb_img.shape) == 2:
                rgb_img = np.stack([rgb_img] * 3, axis=-1)
                print("Detected grayscale image, converted to 3-channel")

            # Drop alpha channel if RGBA
            if len(rgb_img.shape) == 3 and rgb_img.shape[2] == 4:
                rgb_img = rgb_img[:, :, :3]
                print("Detected RGBA image, removed alpha channel")

            # Ensure image dtype is uint8
            if rgb_img.dtype != np.uint8:
                rgb_img = (rgb_img * 255).astype(np.uint8)

            masks = seg_data.get('masks', None)
            if masks is None:
                print(f"Segmentation mask not found in {base_name}_seg.npy!")
                continue

            # Call custom function to merge
            seg_merged, relabeling = merge_similar_rgb(
                masks, rgb_img, merge=merge_threshold, debug_mode=debug_mode
            )

            # Update seg_data and save back to file
            
            new_seg_data = copy.deepcopy(seg_data)
            new_seg_data["masks"] = seg_merged
            new_seg_data["filename"] = f"{base_name}.tiff"
            
            #new_seg_data["filename"] = f"{base_name}_merge_seg.npy"
            merged_seg_path = os.path.join(output_folder, f"{base_name}_merged_seg.npy")
            np.save(merged_seg_path, new_seg_data)
            
            print(f"Segmentation data for {base_name} saved to {merged_seg_path}")

            # Save overlay image
            # output_overlay_path = os.path.join(output_folder, f"{base_name}_overlay.png")

            # changed_mask = (masks != seg_merged)
            # merged_labels = list(relabeling.keys())
            # target_labels = list(relabeling.values())
            # merged_from_mask = np.isin(masks, merged_labels) & changed_mask
            # merged_into_mask = np.isin(seg_merged, target_labels)

            # overlay = rgb_img.copy().astype(float) / 255.0
            # overlay[merged_from_mask] = [1, 0, 0]  # Red
            # overlay[merged_into_mask & ~merged_from_mask] = [0, 0, 1]  # Blue

            # plt.imsave(output_overlay_path, overlay)
            # print(f"Overlay result for {base_name} saved to {output_overlay_path}")
            # plt.close()

            # # Compute merge ratio and write to text file
            # ratio_file_path = os.path.join(output_folder, 'merge_ratios.txt')
            # mask_area = np.count_nonzero(masks)
            # overlay_merged_area = np.count_nonzero(merged_from_mask | merged_into_mask)

            # if mask_area == 0:
            #     print(f"No non-background pixels in {base_name}, cannot compute ratio.")
            #     ratio_overlay = None
            # else:
            #     ratio_overlay = overlay_merged_area / mask_area
            #     print(f"{base_name} Overlay merged area ratio = {ratio_overlay:.2%}")

            # with open(ratio_file_path, 'a') as f:
            #     if ratio_overlay is None:
            #         f.write(f"{base_name}: cannot compute ratio (no non-background pixels)\n")
            #     else:
            #         f.write(f"{base_name}: {ratio_overlay:.2%}\n")

if __name__ == "__main__":
    main()
