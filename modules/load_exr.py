import os
import logging

# Import centralized logging setup
try:
    from ..utils.debug_utils import setup_logging
    setup_logging()
except ImportError:
    logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)

# Import EXR utilities
try:
    from ..utils.exr_utils import ExrProcessor, source_signature
except ImportError as exc:
    raise ImportError("EXR utilities are required but not available. Please ensure utils are properly installed.") from exc

class LoadExr:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image_path": ("STRING", {
                    "default": "path/to/image.exr",
                    "tooltip": "Full path to the EXR file"
                }),
                "normalize": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Scale to 0-1 by minimum and maximum: a layer's colour or vector channels together, any "
                               "other channel by itself; a layer with one value everywhere stays as stored. Some "
                               "XYZ vector layers go to -1..1 instead, keeping their sign. Only alpha is clamped. "
                               "Integer IDs and cryptomattes stay as stored. Off: the values stored in the file."
                })
            },
            "optional": {
                "window": (["display", "data+display"], {
                    "default": "display",
                    "tooltip": "Pixel frame of every output. display: the file's display window; overscan is cropped. "
                               "data+display: the display window grown to hold every part's data window; keeps overscan. "
                               "Pixels the file does not store are 0."
                })
            },
            "hidden": {
                "node_id": "UNIQUE_ID",
                "layer_data": "DICT"
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK", "CRYPTOMATTE", "LAYERS", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("image", "alpha", "cryptomatte", "layers", "layer names", "raw layer info", "metadata")

    FUNCTION = "load_image"
    CATEGORY = "Image/EXR"
    HAS_INTERMEDIATE_OUTPUT = True  # ComfyUI sends the preview and badge data again on a cached run

    @classmethod
    def IS_CHANGED(cls, image_path, normalize=False, window="display", **kwargs):
        """
        Reload only when an input changed, or the file or a cryptomatte manifest sidecar it names
        (manif_file) changed, appeared or went away; see source_signature.
        """
        try:
            if not os.path.isfile(image_path):
                return float("NaN")  # File doesn't exist, always try to load
            return f"{normalize}_{window}_{source_signature(image_path)}"
        except Exception:
            # If we can't access file info, always try to load
            return float("NaN")

    def load_image(self, image_path: str, normalize: bool = False,
                   node_id: str = None, layer_data: dict = None, window: str = "display", **kwargs) -> dict:
        """
        Load a single EXR image with every part, layer and channel it holds.
        Returns, with h and w the size of the pixel frame that `window` selects:
        - image [1,h,w,3]: the first part with R, G, B, else with Y, else the file's first layer
        - alpha [1,h,w]: that part's A, or 1 inside its data window when it has none
        - cryptomatte: dict of float32 [1,h,w,C] tensors, from the file's cryptomatte metadata
        - layers: dict of every other channel, [1,h,w] for 1 channel, [1,h,w,C] for more
          (float32; int64 for uint channels; float64 for a mix)
        - layer names: the sorted `layers` keys, then the `cryptomatte` keys as "crypto:<key>"
        - raw layer info: list of all channel names in the file
        - metadata: JSON string
        """

        # Check for OIIO availability
        ExrProcessor.check_oiio_availability()

        try:
            # Validate single image path
            if not os.path.isfile(image_path):
                raise FileNotFoundError(f"Image not found: {image_path}")

            # Use shared EXR processing functionality
            return ExrProcessor.process_exr_data(image_path, normalize, node_id, layer_data, window)

        except Exception as e:
            logger.error(f"Error loading EXR file {image_path}: {e!s}")
            raise
