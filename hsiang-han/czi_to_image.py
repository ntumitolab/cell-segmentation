import argparse
import glob
import os
import sys

import cv2
import numpy as np
from tifffile import imwrite
from tqdm import tqdm


def parse_resize(values):
    """Parse --resize into a (width, height) tuple."""
    if values is None:
        return None
    if len(values) == 1:
        size = values[0]
        if size <= 0:
            raise ValueError("Resize dimensions must be positive.")
        return (size, size)
    if len(values) == 2:
        width, height = values
        if width <= 0 or height <= 0:
            raise ValueError("Resize dimensions must be positive.")
        return (width, height)
    raise ValueError("--resize accepts 1 value (SIZE) or 2 values (WIDTH HEIGHT).")


def save_image(img, output_file, output_format):
    """Save a 2D/3D image in tif, png, or jpg format."""
    if output_format == "tif":
        imwrite(output_file, img)
    elif output_format == "png":
        cv2.imwrite(output_file, img)
    elif output_format == "jpg":
        if img.dtype != np.uint8:
            if img.max() > img.min():
                img_8 = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            else:
                img_8 = np.zeros_like(img, dtype=np.uint8)
        else:
            img_8 = img
        cv2.imwrite(output_file, img_8, [cv2.IMWRITE_JPEG_QUALITY, 90])
    else:
        raise ValueError(f"Unsupported output format: {output_format}")


def resolve_time_axis(dims_shape, timepoint):
    """Determine which time/phase axis to read and which indices to export."""
    t_end = max(dims_shape["T"]) if "T" in dims_shape else 0
    h_end = max(dims_shape["H"]) if "H" in dims_shape else 0

    if t_end == 0 and h_end == 0:
        axis, length = None, 1
    elif t_end >= h_end:
        axis, length = "T", t_end
    else:
        axis, length = "H", h_end

    if timepoint is not None:
        if not (0 <= timepoint < length):
            raise ValueError(
                f"Requested timepoint {timepoint} is out of range [0, {length - 1}] "
                f"for axis {axis or 'single-frame'}."
            )
        indices = [timepoint]
    else:
        indices = range(length)

    return axis, indices


def convert_czi_to_image(
    input_file,
    output_dir,
    output_format="tif",
    channel=0,
    z_slice=0,
    timepoint=None,
    resize=None,
):
    """Convert a single .czi file into image file(s)."""
    from aicspylibczi import CziFile

    czi = CziFile(input_file)
    dims_shape = czi.get_dims_shape()[0]
    axis, indices = resolve_time_axis(dims_shape, timepoint)

    filename = os.path.splitext(os.path.basename(input_file))[0]

    for t in tqdm(indices, desc=f"Timepoints ({filename})", unit="frame"):
        read_kwargs = {}
        if "C" in dims_shape:
            read_kwargs["C"] = channel
        if "Z" in dims_shape:
            read_kwargs["Z"] = z_slice
        if axis is not None:
            read_kwargs[axis] = t

        img, _ = czi.read_image(**read_kwargs)
        img = np.squeeze(img).astype(np.uint16)

        if resize is not None:
            img = cv2.resize(img, resize)

        output_file = os.path.join(output_dir, f"{filename}_{t}.{output_format}")
        save_image(img, output_file, output_format)


def build_parser():
    parser = argparse.ArgumentParser(
        description="Convert .czi microscopy files to tif/png/jpg images, with optional resizing."
    )
    parser.add_argument("--input_dir", required=True, help="Directory containing .czi files.")
    parser.add_argument("--output_dir", required=True, help="Directory to save converted images.")
    parser.add_argument(
        "--output_format",
        default="tif",
        choices=["tif", "png", "jpg"],
        help="Output image format (default: tif).",
    )
    parser.add_argument(
        "--channel",
        type=int,
        default=0,
        help="Channel index (C) to extract (default: 0).",
    )
    parser.add_argument(
        "--z_slice",
        type=int,
        default=0,
        help="Z-slice index (Z) to extract (default: 0).",
    )
    parser.add_argument(
        "--timepoint",
        type=int,
        default=None,
        help="Single timepoint/phase index (T/H) to extract. Omit to export all.",
    )
    parser.add_argument(
        "--resize",
        type=int,
        nargs="+",
        default=None,
        metavar="DIM",
        help="Optional resize target: one int for square (SIZE) or two ints (WIDTH HEIGHT).",
    )
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    try:
        resize = parse_resize(args.resize)
    except ValueError as exc:
        parser.error(str(exc))

    if not os.path.isdir(args.input_dir):
        print(f"Error: Input directory '{args.input_dir}' does not exist.", file=sys.stderr)
        sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)

    czi_files = sorted(glob.glob(os.path.join(args.input_dir, "*.czi")))
    if not czi_files:
        print(f"No .czi files found in '{args.input_dir}'.")
        return

    try:
        import aicspylibczi  # noqa: F401
    except ImportError:
        print(
            "Error: 'aicspylibczi' is required to read .czi files. "
            "Install it with e.g. 'uv add aicspylibczi' or 'pip install aicspylibczi'.",
            file=sys.stderr,
        )
        sys.exit(1)

    for czi_file in tqdm(czi_files, desc="Processing czi files", unit="file"):
        convert_czi_to_image(
            czi_file,
            args.output_dir,
            output_format=args.output_format,
            channel=args.channel,
            z_slice=args.z_slice,
            timepoint=args.timepoint,
            resize=resize,
        )


if __name__ == "__main__":
    main()
