import os
import logging

# Import centralized logging setup
try:
    from ..utils.debug_utils import setup_logging
    setup_logging()
except ImportError:
    logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)

# Import EXR and sequence utilities
try:
    from ..utils.exr_utils import ExrProcessor, file_signature, metadata_json, source_signature
    from ..utils.exr_sequence import load_exr_sequence
    from ..utils.sequence_utils import SequenceHandler
    from ..utils.debug_utils import debug_log, format_tensor_info
    from ..utils.preview_utils import generate_preview_for_comfyui
    from ..utils.ui_warnings import image_ui
except ImportError as e:
    raise ImportError(f"Required utilities are not available: {e!s}. Please ensure utils are properly installed.") from e


class LoadExrSequence:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "sequence_path": ("STRING", {
                    "default": "path/to/sequence_####.exr",
                    "tooltip": "Path of the frames with #### where the frame number goes, e.g. render_####.exr. Use "
                               "2 or more #, in the file name only; their count is the minimum number of digits."
                }),
                "start_frame": ("INT", {
                    "default": 1,
                    "min": 0,
                    "max": 999999,
                    "tooltip": "First frame to load."
                }),
                "end_frame": ("INT", {
                    "default": 100,
                    "min": 1,
                    "max": 999999,
                    "tooltip": "Last frame to load, included when a step lands on it (1 to 10 by 4 loads 1, 5, 9). "
                               "Below start_frame, only start_frame is loaded."
                }),
                "frame_step": ("INT", {
                    "default": 1,
                    "min": 1,
                    "max": 100,
                    "tooltip": "Step between frames"
                }),
                "normalize": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "As in Load EXR, for each frame by itself: scale to 0-1 by minimum and maximum, a layer's "
                               "colour or vector channels together and any other channel by itself; a layer with "
                               "one value everywhere stays as stored. Some XYZ vector layers go to -1..1 instead, "
                               "keeping their sign. Only alpha is clamped. Integer IDs and cryptomattes stay as "
                               "stored. Off: the values stored in the files."
                })
            },
            "optional": {
                "window": (["display", "data+display"], {
                    "default": "display",
                    "tooltip": "Pixel frame of every output. display: the display window, which must be the same in every "
                               "frame; overscan is cropped. data+display: the union of every frame's display and data "
                               "windows; keeps overscan. Pixels a file does not store are 0."
                }),
                "missing_frame_fill": (["magenta", "white", "black", "error"], {
                    "default": "magenta",
                    "tooltip": "What a frame that is missing or cannot be read holds, and a layer that a frame does not "
                               "have. Integer layers and cryptomattes always get 0, because any other value is an ID. "
                               "error: stop instead."
                })
            },
            "hidden": {
                "node_id": "UNIQUE_ID",
                "layer_data": "DICT"
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK", "CRYPTOMATTE", "LAYERS", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("sequence", "alpha", "cryptomatte", "layers", "layer names", "raw layer info", "metadata")

    FUNCTION = "load_sequence"
    CATEGORY = "Image/EXR"
    HAS_INTERMEDIATE_OUTPUT = True  # ComfyUI sends the preview and badge data again on a cached run

    @classmethod
    def IS_CHANGED(cls, sequence_path, start_frame, end_frame, frame_step, normalize=False,
                   window="display", missing_frame_fill="magenta", **kwargs):
        """
        Reload only when an input changed, or a frame or a cryptomatte manifest sidecar a frame names
        (manif_file) changed, appeared or went away; see _frame_signature.
        """
        try:
            start_frame, end_frame, frame_step = SequenceHandler.validate_sequence_parameters(
                start_frame, end_frame, frame_step
            )
            paths = cls._frame_paths(sequence_path, start_frame, end_frame, frame_step)
            file_stats = [cls._frame_signature(path) for path in paths]
            if set(file_stats) == {"missing"}:
                return float("NaN")  # No files found, always try

            parameters = (sequence_path, start_frame, end_frame, frame_step, normalize, window, missing_frame_fill)
            return "_".join([*map(str, parameters), *file_stats])
        except Exception:
            # If anything goes wrong, always try to load
            return float("NaN")

    @staticmethod
    def _frame_signature(path) -> str:
        """One frame's part of the key: its source_signature (the file and its sidecars).

        A frame whose header cannot be read counts by its file alone, and a
        frame that is not there is "missing", so that one bad frame does not
        make the whole key NaN (which reruns the node every time).
        """
        signature = file_signature(path)
        if signature == "missing":
            return signature
        try:
            return source_signature(path)
        except (OSError, ValueError):  # what read_parts raises for a file it cannot read
            return signature

    @staticmethod
    def _frame_paths(sequence_path, start_frame, end_frame, frame_step):
        """The path of every selected frame, in batch order, whether or not the file exists."""
        if not SequenceHandler.detect_sequence_pattern(sequence_path):
            raise ValueError(f"Sequence path must contain #### pattern for frame numbers: {sequence_path}")
        return SequenceHandler.generate_frame_paths(sequence_path, start_frame, end_frame, frame_step)

    def load_sequence(self, sequence_path: str, start_frame: int, end_frame: int, frame_step: int,
                     normalize: bool = False, node_id: str = None, layer_data: dict = None,
                     window: str = "display", missing_frame_fill: str = "magenta", **kwargs) -> dict:
        """
        Load a sequence of EXR files as batched tensors.

        Batch index i is the i-th selected frame, also when its file is missing or cannot be read.
        Each frame is loaded exactly as Load EXR loads it, so normalize scales each frame by itself.
        The outputs are Load EXR's, with a batch size B of the number of selected frames:
        - sequence [B,h,w,3]
        - alpha [B,h,w]
        - cryptomatte: dict of float32 [B,h,w,C] tensors
        - layers: dict of [B,h,w] or [B,h,w,C] tensors, with every layer that any frame has
        - layer names: the sorted `layers` keys, then the `cryptomatte` keys as "crypto:<key>"
        - raw layer info: list of all channel names in the first loaded frame
        - metadata: JSON string; `sequence_info` lists the frames and layers that were filled
        """

        # Check for OIIO availability
        ExrProcessor.check_oiio_availability()

        try:
            # Validate and sanitize sequence parameters
            start_frame, end_frame, frame_step = SequenceHandler.validate_sequence_parameters(
                start_frame, end_frame, frame_step
            )
            paths = self._frame_paths(sequence_path, start_frame, end_frame, frame_step)
            if not any(os.path.isfile(path) for path in paths):  # FileNotFoundError, as Load EXR raises for its file
                last = f" to {os.path.basename(paths[-1])}" if len(paths) > 1 else ""
                raise FileNotFoundError(
                    f"No frame of {sequence_path} exists from frame {start_frame} to {end_frame} (step {frame_step}); "
                    f"looked for {paths[0]}{last}"
                )
            debug_log(logger, "debug", f"Loading EXR sequence: {len(paths)} frames",
                     f"Loading EXR sequence: {sequence_path} (start={start_frame}, end={end_frame}, step={frame_step})")
            loaded = load_exr_sequence(paths, normalize, window, missing_frame_fill)
            loaded.metadata["sequence_info"] = {
                "is_sequence": True,
                "pattern": sequence_path,
                "start_frame": start_frame,
                "end_frame": end_frame,
                "frame_step": frame_step,
                "total_frames": len(paths),
                **loaded.metadata["sequence_info"]
            }

            debug_log(logger, "info", f"Sequence loaded: {len(paths)} frames, RGB shape: {format_tensor_info(loaded.image.shape, loaded.image.dtype)}",
                     f"Successfully loaded sequence: {len(paths)} frames, RGB batch shape: {loaded.image.shape}, "
                     f"Alpha batch shape: {loaded.alpha.shape}, {len(loaded.layers)} layer types, {len(loaded.cryptomatte)} cryptomatte types")

            # Return same structure as single image but with batched tensors
            result = [*loaded[:-1], metadata_json(loaded.metadata)]

            # Generate preview for sequence (first frame) at full resolution
            preview_result = generate_preview_for_comfyui(loaded.image, sequence_path, is_sequence=True, frame_index=0)

            ui = {"images": preview_result or [], **image_ui(loaded.image, is_sequence=True)}
            return {"ui": ui, "result": result}

        except Exception as e:
            logger.error(f"Error loading EXR sequence {sequence_path}: {e!s}")
            raise
