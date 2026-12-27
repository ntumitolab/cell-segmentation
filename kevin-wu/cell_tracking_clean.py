import numpy as np
import os
import re
from scipy.spatial import distance
import cv2
import csv
from skimage.measure import label, regionprops

def natural_key(string):
    """Key function for natural sorting"""
    return [int(s) if s.isdigit() else s for s in re.split(r'(\d+)', string)]

def calculate_iou(mask1, mask2):
    """Compute IoU (Intersection over Union) between two masks"""
    intersection = np.logical_and(mask1, mask2)
    union = np.logical_or(mask1, mask2)
    iou = np.sum(intersection) / np.sum(union) if np.sum(union) > 0 else 0
    return iou

def process_tracking(npy_folder):
    """Run cell tracking and return tracking results"""
    # Initialize tracking results
    global_color_assignments = {}  # Store global ID assigned to each cell per timepoint
    parent_map = {}  # Store parent cell ID for each cell
    generation_map = {}  # Store generation number for each cell
    current_global_id = 1  # Global ID counter
    
    # Collect and sort all .npy files
    npy_files = [f for f in os.listdir(npy_folder) 
                 if (f.endswith('_seg.npy') or f.endswith('_seg_updated.npy'))
                 and not f.endswith('_merged_seg.npy')]
    npy_files.sort(key=natural_key)
    
    # Load merged mask data
    merged_data = {}
    for npy_file in npy_files:
        base_name = re.sub(r'_seg(_updated)?$', '', os.path.splitext(npy_file)[0])
        merged_file = f"{base_name}_merged_seg.npy"
        merged_path = os.path.join(npy_folder, merged_file)
        
        if os.path.exists(merged_path):
            data = np.load(merged_path, allow_pickle=True).item()
            if 'masks' in data:
                time_match = re.search(r'T(\d+)', npy_file)
                time_point = int(time_match.group(1)) if time_match else -1
                merged_data[time_point] = data['masks']
    
    # Process each timepoint
    prev_masks = None
    prev_time = None
    
    for npy_file in npy_files:
        # Load current frame mask
        data = np.load(os.path.join(npy_folder, npy_file), allow_pickle=True).item()
        if 'masks' not in data:
            continue
            
        current_masks = data['masks']
        time_match = re.search(r'T(\d+)', npy_file)
        current_time = int(time_match.group(1)) if time_match else -1
        
        # Get current frame merged mask
        current_merged_mask = merged_data.get(current_time, None)
        
        # Process each cell label
        for label in np.unique(current_masks)[1:]:  # Skip background 0
            if current_time == 0:
                # T0: group by merged mask
                if current_merged_mask is not None:
                    label_region = (current_masks == label)
                    for ml in np.unique(current_merged_mask)[1:]:
                        merged_region = (current_merged_mask == ml)
                        if np.sum(np.logical_and(label_region, merged_region)) > 0:
                            global_color_assignments[(current_time, label)] = str(ml)
                            generation_map[(current_time, label)] = 0
                            break
                    else:
                        global_color_assignments[(current_time, label)] = f"cell_{label}"
                        generation_map[(current_time, label)] = 0
            else:
                # Tn: find best match
                current_cell_mask = (current_masks == label)
                best_iou = 0.7  # IoU threshold
                best_prev_label = None
                
                if prev_masks is not None:
                    # Compare with all cells in the previous frame
                    for prev_label in np.unique(prev_masks)[1:]:
                        prev_cell_mask = (prev_masks == prev_label)
                        iou = calculate_iou(current_cell_mask, prev_cell_mask)
                        if iou > best_iou:
                            best_iou = iou
                            best_prev_label = prev_label
                
                if best_prev_label is not None:
                    # Found matching parent cell
                    parent_id = global_color_assignments.get((prev_time, best_prev_label))
                    global_color_assignments[(current_time, label)] = parent_id
                    parent_map[parent_id] = parent_id
                    generation_map[(current_time, label)] = generation_map.get((prev_time, best_prev_label), 0)
                else:
                    # Check if this is a division event
                    if current_merged_mask is not None:
                        label_region = (current_masks == label)
                        for ml in np.unique(current_merged_mask)[1:]:
                            merged_region = (current_merged_mask == ml)
                            if np.sum(np.logical_and(label_region, merged_region)) > 0:
                                # Count cells in the same merged group
                                count = len([k for k, v in global_color_assignments.items() 
                                         if k[0] == current_time and 
                                         v.startswith(f"merged_{ml}")])
                                new_id = f"merged_{ml}_{count + 1}"
                                global_color_assignments[(current_time, label)] = str(ml)
                                parent_map[new_id] = str(ml)

                                # Get previous generation and add 1
                                parent_generation = 0
                                for (t, l), g in global_color_assignments.items():
                                    if t == current_time - 1 and g == str(ml):
                                        parent_generation = generation_map.get((t, l), 0)
                                        break
                                generation_map[(current_time, label)] = parent_generation + 1
                                break
                        else:
                            # New cell
                            new_id = f"cell_{current_global_id}"
                            global_color_assignments[(current_time, label)] = new_id
                            current_global_id += 1
                            generation_map[(current_time, label)] = 0
                    else:
                        # No merged mask info
                        new_id = f"cell_{current_global_id}"
                        global_color_assignments[(current_time, label)] = new_id
                        current_global_id += 1
                        generation_map[(current_time, label)] = 0
        
        # Update previous frame info
        prev_masks = current_masks
        prev_time = current_time
    
    return {
        'global_color_assignments': global_color_assignments,
        'parent_map': parent_map,
        'generation_map': generation_map
    }


# def extract_and_classify_labels(
#     npy_folder,
#     output_folder,
#     save_merged_crops=True,
#     image_root="/home/kevinwu/Desktop/output_folder/out/"
# ):
#     """
#     Only classifies and (optionally) exports merged regions, saving both .tiff and .npy for every merged block.
#     - Classified into 1to1/1to2/1to3/1to4 by the number k of overlapping seg labels in each merged block
#     - If the original image exists with matching size, save its crop; otherwise save the binary mask image (.tiff)
#     - .npy stores a dict with: base, label_id, category, k, overlap_labels, bbox, merged_crop_mask, seg_crop_mask, has_original_image
#     - summary_all.txt logs the classification result and output filenames for each merged block
#     """
#     os.makedirs(output_folder, exist_ok=True)

#     # Create category subfolders
#     categories = ["1to1", "1to2", "1to3", "1to4"]
#     for cat in categories:
#         os.makedirs(os.path.join(output_folder, cat), exist_ok=True)

#     summary_path = os.path.join(output_folder, "summary_all.txt")
#     summary_lines = []

#     # Only process *_merged_seg.npy
#     npy_files = [f for f in os.listdir(npy_folder) if f.endswith('_merged_seg.npy')]
#     npy_files.sort()

#     for merged_fname in npy_files:
#         base_name = re.sub(r'_merged_seg.npy$', '', merged_fname)
#         seg_fname = base_name + '_seg.npy'
#         merged_path = os.path.join(npy_folder, merged_fname)
#         seg_path = os.path.join(npy_folder, seg_fname)

#         if not os.path.exists(seg_path):
#             print(f" Corresponding original file not found: {seg_fname}")
#             continue

#         merged_data = np.load(merged_path, allow_pickle=True).item()
#         seg_data = np.load(seg_path, allow_pickle=True).item()

#         merged_mask = merged_data.get("masks")
#         seg_mask = seg_data.get("masks")
#         if merged_mask is None or seg_mask is None:
#             print(f" {merged_fname} or {seg_fname} is missing 'masks'")
#             continue

#         # Original image path
#         img_path = os.path.join(image_root, base_name + ".tiff")
#         if os.path.exists(img_path):
#             original_img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
#         else:
#             original_img = None

#         # Size check
#         H, W = merged_mask.shape[:2]
#         if original_img is not None:
#             if original_img.ndim == 2:
#                 h_img, w_img = original_img.shape
#             else:
#                 h_img, w_img = original_img.shape[:2]
#             if (H, W) != (h_img, w_img):
#                 print(f"⚠️ Size mismatch: mask=({H},{W}) vs image=({h_img},{w_img}), using mask image instead")
#                 original_img = None

#         assert merged_mask.shape == seg_mask.shape, "mask size mismatch"

#         # Iterate over merged labels
#         merged_labels = np.unique(merged_mask)
#         merged_labels = merged_labels[merged_labels != 0]

#         for label_id in merged_labels:
#             region_mask = (merged_mask == label_id)
#             coords = np.argwhere(region_mask)
#             if coords.size == 0:
#                 continue

#             y_min, x_min = coords.min(axis=0)
#             y_max, x_max = coords.max(axis=0)

#             # Classify: count seg labels inside this merged region
#             overlap_labels = np.unique(seg_mask[region_mask])
#             overlap_labels = overlap_labels[overlap_labels != 0]
#             k = len(overlap_labels)
#             if   k == 1: category = "1to1"
#             elif k == 2: category = "1to2"
#             elif k == 3: category = "1to3"
#             else:        category = "1to4"

#             # Prepare output filenames (matching .tiff and .npy)
#             stem = f"{base_name}_label_{label_id}"
#             tiff_path = os.path.join(output_folder, category, stem + ".tiff")
#             npy_out_path = os.path.join(output_folder, category, stem + ".npy")

#             # Build cropped arrays
#             merged_region_mask_crop = region_mask[y_min:y_max+1, x_min:x_max+1].astype(np.uint8)
#             seg_region_mask_crop = (seg_mask[y_min:y_max+1, x_min:x_max+1] > 0).astype(np.uint8)

#             # Image output (tiff): original crop or mask image
#             has_original = False
#             if save_merged_crops:
#                 if original_img is not None:
#                     crop = original_img[y_min:y_max+1, x_min:x_max+1]
#                     has_original = True
#                 else:
#                     # Use binary merged mask as single-channel image
#                     crop = (merged_region_mask_crop * 255).astype(np.uint8)

#                 # Ensure writable as tiff
#                 cv2.imwrite(tiff_path, crop)

#             # Save full metadata to .npy (for later training/reconstruction)
#             out_dict = {
#                 "base": base_name,
#                 "label_id": int(label_id),
#                 "category": category,
#                 "k": int(k),
#                 "overlap_labels": [int(v) for v in overlap_labels.tolist()],
#                 "bbox": [int(y_min), int(x_min), int(y_max), int(x_max)],  # [ymin, xmin, ymax, xmax]
#                 "merged_crop_mask": merged_region_mask_crop,              # Cropped binary mask of this merged region
#                 "seg_crop_mask": seg_region_mask_crop,                    # Binary mask of any seg label inside this region
#                 "has_original_image": bool(has_original),
#                 "source": {
#                     "merged_path": merged_path,
#                     "seg_path": seg_path,
#                     "image_path": (img_path if os.path.exists(img_path) else None),
#                 },
#             }
#             # Note: reload with allow_pickle=True since dict contains bool/np.ndarray objects
#             np.save(npy_out_path, out_dict, allow_pickle=True)

#             # Summary
#             summary_lines.append(
#                 f"[{base_name}] MergedLabel={label_id}  "
#                 f"overlap={list(map(int, overlap_labels))}  "
#                 f"count={k}  category={category}  "
#                 f"tiff={os.path.basename(tiff_path) if save_merged_crops else 'N/A'}  "
#                 f"npy={os.path.basename(npy_out_path)}\n"
#             )

#             print(f" {base_name} label {label_id} → {category} (saved .tiff and .npy to {category}/)")

#     # Write summary
#     with open(summary_path, "w") as f:
#         f.writelines(summary_lines)
#     print(f" Summary written to: {summary_path}")

# # Save single-cell and multi-cell crops
# def extract_and_classify_labels(
#     npy_folder,
#     output_folder,
#     image_root="/home/kevinwu/Desktop/output_folder/out/",
#     save_merged_crops=True,
#     save_single_cells=True
# ):
#     """
#     For each merged block:
#       - Save .tiff (original crop or mask) + .npy (meta)
#       - If k>=2 and save_single_cells=True, also crop each seg single cell and save .tiff + .npy
#     """
#     os.makedirs(output_folder, exist_ok=True)
#     categories = ["1to1", "1to2", "1to3", "1to4"]
#     for cat in categories:
#         os.makedirs(os.path.join(output_folder, cat), exist_ok=True)

#     summary_path = os.path.join(output_folder, "summary_all.txt")
#     summary_lines = []

#     npy_files = sorted([f for f in os.listdir(npy_folder) if f.endswith("_merged_seg.npy")])

#     for merged_fname in npy_files:
#         base = re.sub(r"_merged_seg\.npy$", "", merged_fname)
#         seg_fname = base + "_seg.npy"
#         merged_path = os.path.join(npy_folder, merged_fname)
#         seg_path = os.path.join(npy_folder, seg_fname)

#         if not os.path.exists(seg_path):
#             print(f"[Skip] seg not found: {seg_fname}")
#             continue

#         merged_data = np.load(merged_path, allow_pickle=True).item()
#         seg_data = np.load(seg_path, allow_pickle=True).item()
#         merged_mask = merged_data.get("masks")
#         seg_mask = seg_data.get("masks")

#         if merged_mask is None or seg_mask is None:
#             print(f"[Skip] {base}: seg/merged missing 'masks'")
#             continue

#         assert merged_mask.shape == seg_mask.shape, f"{base}: seg/merged size mismatch"
#         H, W = merged_mask.shape[:2]

#         # Original image
#         img_path = os.path.join(image_root, base + ".tiff")
#         original_img = None
#         if os.path.exists(img_path):
#             original_img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
#             if original_img is not None:
#                 if original_img.ndim == 2:
#                     h_img, w_img = original_img.shape
#                 else:
#                     h_img, w_img = original_img.shape[:2]
#                 if (H, W) != (h_img, w_img):
#                     print(f"⚠️ Size mismatch: mask=({H},{W}) vs image=({h_img},{w_img}), using mask image instead")
#                     original_img = None

#         merged_labels = np.unique(merged_mask)
#         merged_labels = merged_labels[merged_labels != 0]

#         for label_id in merged_labels:
#             region_mask = (merged_mask == label_id)
#             coords = np.argwhere(region_mask)
#             if coords.size == 0: continue

#             y_min, x_min = coords.min(axis=0)
#             y_max, x_max = coords.max(axis=0)

#         # Classify k
#             overlap_labels = np.unique(seg_mask[region_mask])
#             overlap_labels = overlap_labels[overlap_labels != 0]
#             k = len(overlap_labels)
#             if   k == 1: category = "1to1"
#             elif k == 2: category = "1to2"
#             elif k == 3: category = "1to3"
#             else:        category = "1to4"

#             stem = f"{base}_merged_{label_id}"
#             tiff_out = os.path.join(output_folder, category, stem + ".tiff")
#             npy_out  = os.path.join(output_folder, category, stem + ".npy")

#             merged_crop_mask = region_mask[y_min:y_max+1, x_min:x_max+1].astype(np.uint8)
#             seg_crop_mask = (seg_mask[y_min:y_max+1, x_min:x_max+1] > 0).astype(np.uint8)

#             # Export merged image
#             has_original = False
#             if save_merged_crops:
#                 if original_img is not None:
#                     crop = original_img[y_min:y_max+1, x_min:x_max+1]
#                     has_original = True
#                 else:
#                     crop = (merged_crop_mask * 255).astype(np.uint8)
#                 cv2.imwrite(tiff_out, crop)

#             out_dict = {
#                 "base": base,
#                 "merged_label": int(label_id),
#                 "category": category,
#                 "k": int(k),
#                 "overlap_labels": [int(v) for v in overlap_labels.tolist()],
#                 "bbox": [int(y_min), int(x_min), int(y_max), int(x_max)],
#                 "merged_crop_mask": merged_crop_mask,
#                 "seg_crop_mask": seg_crop_mask,
#                 "has_original_image": bool(has_original),
#                 "source": {
#                     "merged_path": merged_path,
#                     "seg_path": seg_path,
#                     "image_path": (img_path if os.path.exists(img_path) else None),
#                 },
#             }
#             np.save(npy_out, out_dict, allow_pickle=True)

#             # If cropping individual cells
#             if save_single_cells and k >= 2:
#                 for s in overlap_labels:
#                     single_mask = (seg_mask == s) & region_mask
#                     if not np.any(single_mask): continue
#                     syx = np.argwhere(single_mask)
#                     sy_min, sx_min = syx.min(axis=0)
#                     sy_max, sx_max = syx.max(axis=0)

#                     # Crop
#                     if original_img is not None:
#                         cell_crop = original_img[sy_min:sy_max+1, sx_min:sx_max+1].copy()
#                         local_mask = single_mask[sy_min:sy_max+1, sx_min:sx_max+1]
#                         if cell_crop.ndim == 2:
#                             cell_crop[~local_mask] = 0
#                         else:
#                             cell_crop[~local_mask] = 0
#                     else:
#                         cell_crop = (single_mask[sy_min:sy_max+1, sx_min:sx_max+1].astype(np.uint8) * 255)

#                     cell_name = f"{base}_merged_{label_id}_seg{s}"
#                     tiff_cell = os.path.join(output_folder, category, cell_name + ".tiff")
#                     npy_cell  = os.path.join(output_folder, category, cell_name + ".npy")

#                     cv2.imwrite(tiff_cell, cell_crop)

#                     cell_dict = {
#                         "base": base,
#                         "merged_label": int(label_id),
#                         "seg_label": int(s),
#                         "category": category,
#                         "bbox": [int(sy_min), int(sx_min), int(sy_max), int(sx_max)],
#                         "mask": single_mask[sy_min:sy_max+1, sx_min:sx_max+1].astype(np.uint8),
#                         "has_original_image": original_img is not None,
#                     }
#                     np.save(npy_cell, cell_dict, allow_pickle=True)

#             summary_lines.append(
#                 f"[{base}] merged={label_id} k={k} category={category} "
#                 f"tiff={os.path.basename(tiff_out)} npy={os.path.basename(npy_out)}\n"
#             )
#             print(f"{base} merged={label_id} → {category} (saved merged .tiff/.npy, single cells: {('yes' if (save_single_cells and k>=2) else 'no')})")

#     with open(summary_path, "w") as f:
#         f.writelines(summary_lines)
#     print(f"Summary written to: {summary_path}")




# def extract_and_classify_labels(npy_folder, output_folder, save_merged_crops=True):
#     """
#     Only classifies and (optionally) exports merged region crops, without cropping individual seg cells.
#     - Classified into 1to1/1to2/1to3/1to4 by the number k of overlapping seg labels in each merged block
#     - If the original image exists with matching size, save merged region crop; otherwise save binary mask
#     - Write summary_all.txt logging the classification result of each merged block
#     """
#     os.makedirs(output_folder, exist_ok=True)

#     # Create category subfolders (unified naming with 1to4)
#     categories = ["1to1", "1to2", "1to3", "1to4"]
#     for cat in categories:
#         os.makedirs(os.path.join(output_folder, cat), exist_ok=True)

#     summary_path = os.path.join(output_folder, "summary_all.txt")
#     summary_lines = []

#     # Only search for *_merged_seg.npy
#     npy_files = [f for f in os.listdir(npy_folder) if f.endswith('_merged_seg.npy')]
#     npy_files.sort()

#     # Fixed original image folder (modify as needed)
#     image_root = "/home/kevinwu/Desktop/output_folder/out/"

#     for merged_fname in npy_files:
#         base_name = re.sub(r'_merged_seg.npy$', '', merged_fname)
#         seg_fname = base_name + '_seg.npy'
#         merged_path = os.path.join(npy_folder, merged_fname)
#         seg_path = os.path.join(npy_folder, seg_fname)

#         if not os.path.exists(seg_path):
#             print(f" Corresponding original file not found: {seg_fname}")
#             continue

#         merged_data = np.load(merged_path, allow_pickle=True).item()
#         seg_data = np.load(seg_path, allow_pickle=True).item()

#         merged_mask = merged_data.get("masks")
#         seg_mask = seg_data.get("masks")
#         if merged_mask is None or seg_mask is None:
#             print(f" {merged_fname} or {seg_fname} is missing 'masks'")
#             continue

#         # --- Load original image from fixed folder (used for cropping only if present and size matches) ---
#         img_path = os.path.join(image_root, base_name + ".tiff")
#         if not os.path.exists(img_path):
#             original_img = None
#         else:
#             original_img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)

#         # Size check
#         H, W = merged_mask.shape[:2]
#         if original_img is not None:
#             if original_img.ndim == 2:
#                 h_img, w_img = original_img.shape
#             else:
#                 h_img, w_img = original_img.shape[:2]
#             if (H, W) != (h_img, w_img):
#                 print(f"⚠️ Size mismatch: mask=({H},{W}) vs image=({h_img},{w_img}), using mask output instead")
#                 original_img = None

#         assert merged_mask.shape == seg_mask.shape, "mask size mismatch"

#         # Iterate over merged labels
#         merged_labels = np.unique(merged_mask)
#         merged_labels = merged_labels[merged_labels != 0]

#         for label_id in merged_labels:
#             region_mask = (merged_mask == label_id)
#             coords = np.argwhere(region_mask)
#             if coords.size == 0:
#                 continue

#             y_min, x_min = coords.min(axis=0)
#             y_max, x_max = coords.max(axis=0)

#             # Classify (count distinct seg labels inside this merged region)
#             overlap_labels = np.unique(seg_mask[region_mask])
#             overlap_labels = overlap_labels[overlap_labels != 0]
#             k = len(overlap_labels)
#             if   k == 1: category = "1to1"
#             elif k == 2: category = "1to2"
#             elif k == 3: category = "1to3"
#             else:        category = "1to4"

#             merged_name = f"{base_name}_label_{label_id}.png"

#             # Only export merged region (original crop or mask), no per-cell seg cropping
#             if save_merged_crops:
#                 if original_img is not None:
#                     merged_crop = original_img[y_min:y_max+1, x_min:x_max+1]
#                     cv2.imwrite(os.path.join(output_folder, category, merged_name), merged_crop)
#                 else:
#                     merged_crop = (region_mask[y_min:y_max+1, x_min:x_max+1].astype(np.uint8) * 255)
#                     cv2.imwrite(os.path.join(output_folder, category, merged_name), merged_crop)

#             # Accumulate summary
#             summary_lines.append(
#                 f"[{base_name}] MergedLabel={label_id}  "
#                 f"overlap={list(map(int, overlap_labels))}  "
#                 f"count={k}  category={category}  "
#                 f"merged_crop={merged_name if save_merged_crops else 'N/A'}\n"
#             )

#             print(f" {base_name} label {label_id} → {category} (saved to {category}/ without per-cell cropping)")

#     with open(summary_path, "w") as f:
#         f.writelines(summary_lines)

#     print(f" Summary written to: {summary_path}")





def extract_and_classify_labels(
    npy_folder,
    output_folder,
    image_root="/home/kevinwu/Desktop/output_folder/out/",
    save_single_cells=True
):
    """
    Only exports cropped single cells, without saving the merged block.
    """
    os.makedirs(output_folder, exist_ok=True)
    categories = ["1to1", "1to2", "1to3", "1to4"]
    for cat in categories:
        os.makedirs(os.path.join(output_folder, cat), exist_ok=True)

    summary_path = os.path.join(output_folder, "summary_all.txt")
    summary_lines = []

    npy_files = sorted([f for f in os.listdir(npy_folder) if f.endswith("_merged_seg.npy")])

    for merged_fname in npy_files:
        base = re.sub(r"_merged_seg\.npy$", "", merged_fname)
        seg_fname = base + "_seg.npy"
        merged_path = os.path.join(npy_folder, merged_fname)
        seg_path = os.path.join(npy_folder, seg_fname)

        if not os.path.exists(seg_path):
            print(f"[Skip] seg not found: {seg_fname}")
            continue

        merged_data = np.load(merged_path, allow_pickle=True).item()
        seg_data = np.load(seg_path, allow_pickle=True).item()
        merged_mask = merged_data.get("masks")
        seg_mask = seg_data.get("masks")

        if merged_mask is None or seg_mask is None:
            print(f"[Skip] {base}: seg/merged missing 'masks'")
            continue

        assert merged_mask.shape == seg_mask.shape, f"{base}: seg/merged size mismatch"
        H, W = merged_mask.shape[:2]

        # Original image
        img_path = os.path.join(image_root, base + ".tiff")
        original_img = None
        if os.path.exists(img_path):
            original_img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
            if original_img is not None:
                if original_img.ndim == 2:
                    h_img, w_img = original_img.shape
                else:
                    h_img, w_img = original_img.shape[:2]
                if (H, W) != (h_img, w_img):
                    print(f"⚠️ Size mismatch: mask=({H},{W}) vs image=({h_img},{w_img}), using mask image instead")
                    original_img = None

        merged_labels = np.unique(merged_mask)
        merged_labels = merged_labels[merged_labels != 0]

        for label_id in merged_labels:
            region_mask = (merged_mask == label_id)
            coords = np.argwhere(region_mask)
            if coords.size == 0: continue

            # Find how many seg cells this merged block contains
            overlap_labels = np.unique(seg_mask[region_mask])
            overlap_labels = overlap_labels[overlap_labels != 0]
            k = len(overlap_labels)
            if   k == 1: category = "1to1"
            elif k == 2: category = "1to2"
            elif k == 3: category = "1to3"
            else:        category = "1to4"

            # === Save single cells only ===
            if save_single_cells and k >= 1:   # k>=1 means at least one cell
                for s in overlap_labels:
                    single_mask = (seg_mask == s) & region_mask
                    if not np.any(single_mask): continue
                    syx = np.argwhere(single_mask)
                    sy_min, sx_min = syx.min(axis=0)
                    sy_max, sx_max = syx.max(axis=0)

                    # Crop
                    if original_img is not None:
                        cell_crop = original_img[sy_min:sy_max+1, sx_min:sx_max+1].copy()
                        local_mask = single_mask[sy_min:sy_max+1, sx_min:sx_max+1]
                        if cell_crop.ndim == 2:
                            cell_crop[~local_mask] = 0
                        else:
                            cell_crop[~local_mask] = 0
                    else:
                        cell_crop = (single_mask[sy_min:sy_max+1, sx_min:sx_max+1].astype(np.uint8) * 255)

                    cell_name = f"{base}_merged_{label_id}_seg{s}"
                    tiff_cell = os.path.join(output_folder, category, cell_name + ".tiff")
                    npy_cell  = os.path.join(output_folder, category, cell_name + ".npy")

                    cv2.imwrite(tiff_cell, cell_crop)

                    cell_dict = {
                        "base": base,
                        "merged_label": int(label_id),
                        "seg_label": int(s),
                        "category": category,
                        "bbox": [int(sy_min), int(sx_min), int(sy_max), int(sx_max)],
                        "mask": single_mask[sy_min:sy_max+1, sx_min:sx_max+1].astype(np.uint8),
                        "has_original_image": original_img is not None,
                    }
                    np.save(npy_cell, cell_dict, allow_pickle=True)

                    summary_lines.append(
                        f"[{base}] merged={label_id} seg={s} → {category} "
                        f"tiff={os.path.basename(tiff_cell)} npy={os.path.basename(npy_cell)}\n"
                    )
                print(f"{base} merged={label_id} → {category} (saved {len(overlap_labels)} single cells)")

    with open(summary_path, "w") as f:
        f.writelines(summary_lines)
    print(f"Summary written to: {summary_path}")

    #############################################################
   
 
def main():
    # Set your folder paths
    npy_folder = "/home/kevinwu/Desktop/output_folder/out_old/L/"

    # Run cell tracking
    tracking_result = process_tracking(npy_folder)

    global_ids = tracking_result['global_color_assignments']
    parent_map = tracking_result['parent_map']
    generation_map = tracking_result['generation_map']

    # Print info for each cell
    print("=== Cell Tracking Results ===")
    for (time, label), global_id in sorted(global_ids.items()):
        generation = generation_map.get((time, label), 0)
        parent = parent_map.get(global_id, "N/A")
        print(f"T{time} - Label {label} → Global ID: {global_id}, Generation: {generation}, Parent: {parent}")

    # Optional: save to CSV
    save_csv = True
    if save_csv:
        csv_path = "tracking_output.csv"
        with open(csv_path, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["Time", "Label", "Global_ID", "Generation", "Parent_ID"])
            for (time, label), global_id in sorted(global_ids.items()):
                generation = generation_map.get((time, label), 0)
                parent = parent_map.get(global_id, "N/A")
                writer.writerow([time, label, global_id, generation, parent])
        print(f"\n Tracking results saved to: {csv_path}")

    output_folder = "/home/kevinwu/Desktop/1to4_LMS/"

    extract_and_classify_labels(npy_folder, output_folder)


if __name__ == "__main__":
    main()
