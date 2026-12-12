import os
import re
import torch
import numpy as np
import tifffile
import folder_paths
import logging
import OpenImageIO as oiio

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import cv2 as cv

logger = logging.getLogger(__name__)

# Import debug utilities, preview utilities, and sequence utilities
try:
    from ..utils.debug_utils import debug_log, format_tensor_info
    from ..utils.preview_utils import generate_preview_for_comfyui
    from ..utils.sequence_utils import SequenceHandler
    from ..utils.token_utils import resolve_tokens
except ImportError:
    # Fallback if utils not available
    def debug_log(logger, level, simple_msg, verbose_msg=None, **kwargs):
        getattr(logger, level.lower())(simple_msg)
    def format_tensor_info(tensor_shape, tensor_dtype, name=""):
        return f"{name} shape={tensor_shape}" if name else f"shape={tensor_shape}"
    def generate_preview_for_comfyui(image_tensor, source_path="", is_sequence=False, frame_index=0, full_size=False):
        return None

    # Fallback sequence handler
    class SequenceHandler:
        @staticmethod
        def detect_sequence_pattern(path): return '####' in path if path else False

    def resolve_tokens(template, context=None): return template

class SaverNode:
    """Optimized image saver node with consistent bit depth handling"""

    # Format specifications
    FORMAT_SPECS = {
        "exr": {"depths": [16, 32], "opencv": False},  # EXR only supports half and full float
        "png": {"depths": [8, 16], "opencv": False},  # PNG only supports integer formats
        "jpg": {"depths": [8], "opencv": True},
        "webp": {"depths": [8], "opencv": True},
        "tiff": {"depths": [8, 16, 32], "opencv": False}
    }

    @classmethod
    def INPUT_TYPES(cls):
        # Define format-specific widgets
        format_widgets = {
            "exr": [
                ["bit_depth", ["16", "32"], {"default": "32"}],
                ["exr_compression", ["none", "zip", "zips", "rle", "pxr24", "b44", "b44a", "dwaa", "dwab"], {"default": "zips"}],
                ["save_as_grayscale", "BOOLEAN", {"default": False}]
            ],
            "png": [
                ["bit_depth", ["8", "16"], {"default": "16"}],
                ["save_as_grayscale", "BOOLEAN", {"default": False}]
            ],
            "tiff": [
                ["bit_depth", ["8", "16", "32"], {"default": "16"}],
                ["save_as_grayscale", "BOOLEAN", {"default": False}]
            ],
            "jpg": [
                ["quality", "INT", {"default": 95, "min": 1, "max": 100}]
            ],
            "webp": [
                ["quality", "INT", {"default": 95, "min": 1, "max": 100}]
            ]
        }

        return {
            "required": {
                "images": ("IMAGE",),
                "file_path": ("STRING", {"default": ""}),
                "filename": ("STRING", {"default": "ComfyUI"}),
                "save_mode": (["single", "sequence"], {
                    "default": "single",
                    "tooltip": "single: one file per image, with _0, _1, ... for a batch. sequence: files numbered "
                               "by frame, at the #### in filename or else as _0001. A filename with ## or more is "
                               "always saved as a sequence.",
                }),
                "use_versioning": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Add _v001 to the file name. The number does not go up: a name already in use gets a "
                               "counter instead.",
                }),
                "file_type": (["exr", "png", "jpg", "webp", "tiff"], {"default": "png", "formats": format_widgets}),
            },
            "optional": {
                "start_frame": ("INT", {"default": 1, "min": 0, "tooltip": "Starting frame number for sequence mode"}),
                "frame_step": ("INT", {"default": 1, "min": 1, "tooltip": "Frame number increment for sequence mode"}),
                "source_path": ("STRING", {"default": "", "tooltip": "Input image path for %filename% token"}),
                "layer_name": ("STRING", {"default": "", "tooltip": "Layer name for %layer% token"}),
            },
            "hidden": {
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO",
            },
        }

    RETURN_TYPES = ()
    FUNCTION = "save_images"
    OUTPUT_NODE = True
    CATEGORY = "COCO Tools/Savers"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("NaN")  # Always execute

    def __init__(self):
        self.output_dir = folder_paths.get_output_directory()

    @staticmethod
    def is_grayscale_fast(image: np.ndarray, sample_rate: float = 0.1) -> bool:
        """Fast grayscale detection by sampling pixels"""
        if len(image.shape) == 2 or image.shape[-1] == 1:
            return True
        if image.shape[-1] == 3:
            # Sample 10% of pixels for large images
            total_pixels = image.shape[0] * image.shape[1]
            if total_pixels > 1000000:  # 1MP
                rng = np.random.default_rng(42)
                indices = rng.choice(total_pixels, int(total_pixels * sample_rate), replace=False)
                flat_img = image.reshape(-1, 3)
                sampled = flat_img[indices]
                return np.allclose(sampled[:, 0], sampled[:, 1], rtol=0.01) and \
                       np.allclose(sampled[:, 1], sampled[:, 2], rtol=0.01)
            else:
                return np.allclose(image[..., 0], image[..., 1], rtol=0.01) and \
                       np.allclose(image[..., 1], image[..., 2], rtol=0.01)
        return False

    def validate_bit_depth(self, file_type: str, bit_depth: int) -> int:
        """Validate and adjust bit depth for format"""
        valid_depths = self.FORMAT_SPECS[file_type]["depths"]
        if bit_depth not in valid_depths:
            return valid_depths[0]
        return bit_depth

    def convert_to_grayscale(self, img: np.ndarray) -> np.ndarray:
        """Proper grayscale conversion using luminance weights"""
        if len(img.shape) == 2 or img.shape[-1] == 1:
            return img if img.shape[-1] == 1 else img[..., np.newaxis]

        if img.shape[-1] >= 3:
            # ITU-R BT.709 luminance weights
            weights = np.array([0.2126, 0.7152, 0.0722])
            gray = np.dot(img[..., :3], weights)
            return gray[..., np.newaxis]

        return img[..., 0:1]  # Fallback for 2-channel images

    def prepare_image(self, img_tensor: torch.Tensor, save_as_grayscale: bool, file_type: str = "png") -> np.ndarray:
        """Convert tensor to numpy and prepare channels"""
        # Convert from tensor
        if img_tensor.ndim == 4 and img_tensor.shape[0] == 1:
            img_np = img_tensor.squeeze(0).cpu().numpy()
        else:
            img_np = img_tensor.cpu().numpy()

        # Clip range based on format: EXR preserves full HDR range, others clip to [0,1]
        img_np = img_np.astype(np.float32) if file_type == "exr" else np.clip(img_np, 0, 1).astype(np.float32)

        # Handle channels
        if len(img_np.shape) == 2:
            img_np = img_np[..., np.newaxis]

        # Convert to grayscale if explicitly requested (don't auto-detect for solid colors)
        if save_as_grayscale:
            img_np = self.convert_to_grayscale(img_np)

        return img_np

    @staticmethod
    def quantize(img: np.ndarray, bit_depth: int) -> np.ndarray:
        """Convert [0, 1] floats to 8- or 16-bit codes, rounding each to the nearest code.

        The scaling runs in float64, where float32 times 255 or 65535 is exact, so
        every value goes to the code nearest its exact value. Ties round half to
        even (numpy.rint); for float32 input the only exact tie is 0.5. Values are
        clipped to [0, 1] and NaN is stored as 0, as before.
        """
        dtype = np.uint16 if bit_depth == 16 else np.uint8
        max_code = np.iinfo(dtype).max
        values = np.clip(np.nan_to_num(img.astype(np.float64), nan=0.0), 0.0, 1.0)
        return np.rint(values * max_code).astype(dtype)

    def save_exr(self, img: np.ndarray, path: str, bit_depth: int, compression: str) -> None:
        """Save EXR with proper float handling"""
        # Keep data as float32; OIIO handles half-float conversion internally
        if bit_depth == 16:
            data = img.astype(np.float32)
            pixel_type = oiio.HALF
        else:  # 32
            data = img.astype(np.float32)
            pixel_type = oiio.FLOAT

        data = np.ascontiguousarray(data)
        channels = 1 if data.ndim == 2 else data.shape[-1]

        spec = oiio.ImageSpec(data.shape[1], data.shape[0], channels, pixel_type)
        spec.attribute("compression", compression)
        spec.attribute("Software", "COCO Tools")

        buf = oiio.ImageBuf(spec)
        if not buf.set_pixels(oiio.ROI(), data):
            raise RuntimeError(f"Failed to write EXR {path}: {buf.geterror() or oiio.geterror()}")

        if not buf.write(path):
            raise RuntimeError(f"Failed to write EXR {path}: {buf.geterror() or oiio.geterror()}")

    def save_png(self, img: np.ndarray, path: str, bit_depth: int) -> None:
        """Save PNG with proper bit depth handling"""
        # Convert to appropriate type based on bit depth
        if bit_depth == 16:
            data = self.quantize(img, 16)
            pixel_type = oiio.UINT16
        else:
            # 8-bit, and the fallback for unsupported depths
            data = self.quantize(img, 8)
            pixel_type = oiio.UINT8

        data = np.ascontiguousarray(data)
        channels = 1 if data.ndim == 2 else data.shape[-1]

        spec = oiio.ImageSpec(data.shape[1], data.shape[0], channels, pixel_type)
        spec.attribute("compression", "zip")
        spec.attribute("png:compressionLevel", 9)
        # Store colour and alpha as given. PNG alpha is unassociated (straight);
        # without this OpenImageIO treats the buffer as premultiplied and divides
        # colour by alpha on write.
        spec.attribute("oiio:UnassociatedAlpha", 1)

        buf = oiio.ImageBuf(spec)
        if not buf.set_pixels(oiio.ROI(), data):
            raise RuntimeError(f"Failed to write PNG {path}: {buf.geterror() or oiio.geterror()}")

        if not buf.write(path):
            raise RuntimeError(f"Failed to write PNG {path}: {buf.geterror() or oiio.geterror()}")

    def save_opencv_format(self, img: np.ndarray, path: str, quality: int = 95) -> None:
        """Save JPEG/WebP using OpenCV"""
        # Convert to 8-bit BGR
        data = self.quantize(img, 8)

        # Convert RGB to BGR only for 3+ channel images
        if data.shape[-1] >= 3:
            data = cv.cvtColor(data, cv.COLOR_RGB2BGR)

        # Save with quality setting
        if path.endswith(('.jpg', '.jpeg')):
            params = [cv.IMWRITE_JPEG_QUALITY, quality]
        else:  # webp
            params = [cv.IMWRITE_WEBP_QUALITY, quality]

        # imwrite reports most failures, such as an unwritable directory, by
        # returning False rather than raising
        try:
            written = cv.imwrite(path, data, params)
        except cv.error as e:
            raise RuntimeError(f"Failed to write {path}: {e}") from e
        if not written:
            raise RuntimeError(f"Failed to write {path}: OpenCV could not write the file")

    def save_tiff(self, img: np.ndarray, path: str, bit_depth: int) -> None:
        """Save TIFF with proper bit depth"""
        if bit_depth == 8:
            data = self.quantize(img, 8)
        elif bit_depth == 16:
            data = self.quantize(img, 16)
        else:  # 32: float32, stored as given
            data = img.astype(np.float32)

        # Determine photometric interpretation
        photometric = 'minisblack' if data.shape[-1] == 1 else 'rgb'

        try:
            tifffile.imwrite(path, data, photometric=photometric)
        except Exception as e:
            raise RuntimeError(f"Failed to write TIFF {path}: {e}") from e

    @staticmethod
    def _sequence_filename(filename: str, frame_number: int, marker: str = "") -> str:
        """Build the sequence filename, inserting the marker before the frame number."""
        match = re.search(r'#{2,}', filename)
        if match:
            pad = len(match.group(0))
            frame_str = f'{frame_number:0{pad}d}'
            prefix = filename[:match.start()]
            suffix = filename[match.end():]
            if marker:
                if prefix and prefix[-1] in '._-':
                    return f"{prefix[:-1]}{marker}{prefix[-1]}{frame_str}{suffix}"
                return f"{prefix}{marker}_{frame_str}{suffix}"
            return f"{prefix}{frame_str}{suffix}"
        frame_str = f'{frame_number:04d}'
        if marker:
            return f"{filename}{marker}_{frame_str}"
        return f"{filename}_{frame_str}"

    def get_unique_filepath(self, base_path: str) -> str:
        """Get unique filepath with incremental counter"""
        if not os.path.exists(base_path):
            return base_path

        dir_name = os.path.dirname(base_path)
        base_name = os.path.basename(base_path)
        name, ext = os.path.splitext(base_name)

        max_versions = 9999
        counter = 1
        while True:
            if counter > max_versions:
                raise RuntimeError(f"Exceeded {max_versions} versions for {base_path}")
            new_path = os.path.join(dir_name, f"{name}_{counter}{ext}")
            if not os.path.exists(new_path):
                return new_path
            counter += 1

    def save_images(self, images, file_path, filename, save_mode="single", file_type="png",
                   bit_depth=None, quality=None, save_as_grayscale=None, use_versioning=False,
                   version=1, start_frame=None, frame_step=None, prompt=None, extra_pnginfo=None,
                   exr_compression=None, source_path="", layer_name="", **kwargs):
        """Main save function with optimized pipeline - handles missing contextual inputs and sequence mode"""

        # Provide format-specific defaults for missing inputs
        if bit_depth is None:
            bit_depth = "32" if file_type == "exr" else "16" if file_type in ["png", "tiff"] else "8"

        if quality is None:
            quality = 95  # Default for JPG/WebP

        if save_as_grayscale is None:
            save_as_grayscale = False

        if exr_compression is None:
            exr_compression = "zips"  # Default for EXR

        # Handle sequence parameters with defaults
        if start_frame is None:
            start_frame = 1
        if frame_step is None:
            frame_step = 1

        try:
            # Validate inputs
            bit_depth = int(bit_depth)
            file_type = file_type.lower()

            # Determine if this is sequence mode and validate pattern
            is_sequence_mode = save_mode == "sequence" or SequenceHandler.detect_sequence_pattern(filename)

            debug_log(logger, "debug", f"Saving {len(images)} images in {save_mode} mode",
                     f"Save mode: {save_mode}, Is sequence: {is_sequence_mode}, File type: {file_type}")
            bit_depth = self.validate_bit_depth(file_type, bit_depth)

            # Resolve path tokens (%date%, %time%, %filename%, %layer%)
            token_context = {
                "filename": os.path.splitext(os.path.basename(source_path))[0] if source_path else None,
                "layer": layer_name if layer_name else None,
            }
            file_path = resolve_tokens(file_path, token_context)
            filename = resolve_tokens(filename, token_context)

            # Build base path
            if file_path:
                full_path = os.path.join(self.output_dir, file_path) if not os.path.isabs(file_path) else file_path
                os.makedirs(full_path, exist_ok=True)
                base_path = os.path.join(full_path, filename)
            else:
                base_path = os.path.join(self.output_dir, filename)

            # Add version string
            version_str = f"_v{version:03d}" if use_versioning and version >= 0 else ""

            # Sequence mode: pick ONE collision counter for the whole run,
            # the smallest N such that every frame of the run is free
            seq_dir, seq_name = os.path.split(base_path)
            sequence_marker = version_str
            if is_sequence_mode:
                max_versions = 9999
                for n in range(max_versions + 1):
                    marker = version_str + (f"_{n}" if n else "")
                    paths = [f"{os.path.join(seq_dir, self._sequence_filename(seq_name, start_frame + i * frame_step, marker))}.{file_type}" for i in range(len(images))]
                    if not any(os.path.exists(p) for p in paths):
                        sequence_marker = marker
                        break
                else:
                    raise RuntimeError(f"Exceeded {max_versions} versions for {filename}")

            # Track saved files for preview
            saved_files = []

            # prepare_image keeps the full float range only for "exr". A 32-bit
            # TIFF is float output too, so it is prepared the same way.
            prepare_as = "exr" if file_type == "tiff" and bit_depth == 32 else file_type

            # Process each image - handle single vs sequence mode
            for i, img_tensor in enumerate(images):
                img_np = self.prepare_image(img_tensor, save_as_grayscale, prepare_as)

                # Build output path based on mode
                if is_sequence_mode:
                    # Sequence mode - version and collision marker go before the frame number
                    frame_number = start_frame + (i * frame_step)
                    out_path = f"{os.path.join(seq_dir, self._sequence_filename(seq_name, frame_number, sequence_marker))}.{file_type}"
                else:
                    # Single mode - use index for multiple images
                    frame_str = f"_{i}" if len(images) > 1 else ""
                    out_path = f"{base_path}{version_str}{frame_str}.{file_type}"

                if not is_sequence_mode:
                    out_path = self.get_unique_filepath(out_path)

                # Save based on format
                if file_type == "exr":
                    self.save_exr(img_np, out_path, bit_depth, exr_compression)
                elif file_type == "png":
                    self.save_png(img_np, out_path, bit_depth)
                elif file_type in ["jpg", "jpeg", "webp"]:
                    self.save_opencv_format(img_np, out_path, quality)
                elif file_type == "tiff":
                    self.save_tiff(img_np, out_path, bit_depth)

                # Track saved file info
                saved_files.append({
                    "filename": os.path.basename(out_path),
                    "fullPath": out_path,
                    "format": file_type,
                    "bitDepth": bit_depth,
                    "index": i
                })

            # Generate full resolution preview for saved images
            preview_data = generate_preview_for_comfyui(
                images,
                source_path=f"saver_{len(saved_files)}_files",
                is_sequence=is_sequence_mode or len(saved_files) > 1,
                frame_index=0
            )

            # Log completion
            debug_log(logger, "info", f"Saved {len(saved_files)} files successfully",
                     f"Successfully saved {len(saved_files)} files: {[f['filename'] for f in saved_files]}")

            # Return with preview and saved file info
            result = {
                "ui": {
                    "images": preview_data or [],
                    "saved_files": saved_files
                }
            }

            return result

        except Exception as e:
            debug_log(logger, "error", "Save operation failed", f"Saver error: {e!s}")
            raise RuntimeError(f"Saver error: {e!s}") from e
