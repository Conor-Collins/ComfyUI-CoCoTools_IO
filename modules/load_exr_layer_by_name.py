import json
import os
import torch
import numpy as np
import logging

# Import centralized logging setup
try:
    from ..utils.debug_utils import setup_logging
    setup_logging()
except ImportError:
    logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)

# Import debug utilities
try:
    from ..utils.debug_utils import debug_log, format_layer_names, format_tensor_info, DEBUG_MODE
except ImportError:
    # Fallback if utils not available
    def debug_log(logger, level, simple_msg, verbose_msg=None, **kwargs):
        getattr(logger, level.lower())(simple_msg)
    def format_layer_names(layer_names, max_simple=None):
        return ', '.join(layer_names)
    def format_tensor_info(tensor_shape, tensor_dtype, name=""):
        return f"{name} shape={tensor_shape}" if name else f"shape={tensor_shape}"
    DEBUG_MODE = "simple"

from ..utils.exr_layers import resolve_layer_name, short_channel_name

# float32 holds every integer up to this one exactly.
FLOAT32_EXACT_LIMIT = 2**24


def _metadata_error(problem: str) -> ValueError:
    return ValueError(f"The 'metadata' input {problem}. Connect the 'metadata' output of the EXR loader that gives 'layers'.")


def _layer_channels(layers: dict[str, torch.Tensor], metadata: str | None) -> dict[str, list[str] | int]:
    """What ``resolve_layer_name`` needs to know about each layer's channels.

    That is their short names from the ``layer_info`` of the loader's metadata
    JSON, or only their count when ``metadata`` is None (not connected).
    Metadata that does not describe exactly these layers, each with its
    tensor's channel count, raises a ValueError: its names would be a guess.
    """
    counts = {key: tensor.shape[3] if tensor.ndim == 4 else 1 for key, tensor in layers.items()}
    if metadata is None:
        return counts
    try:
        parsed = json.loads(metadata)
    except (TypeError, ValueError) as error:
        raise _metadata_error(f"is not valid JSON ({error})") from error
    layer_info = parsed.get("layer_info") if isinstance(parsed, dict) else None
    if not isinstance(layer_info, dict):
        raise _metadata_error("has no 'layer_info'")
    if layer_info.keys() != counts.keys():
        raise _metadata_error(
            f"does not match 'layers': it describes {sorted(layer_info)}, but the layers are {sorted(counts)}"
        )
    return {key: _short_names(key, layer_info[key], count) for key, count in counts.items()}


def _short_names(key: str, info, count: int) -> list[str]:
    """One layer's short channel names from its ``layer_info`` entry, checked against the tensor's channel count."""
    names = info.get("channels") if isinstance(info, dict) else None
    if not (isinstance(names, list) and all(isinstance(name, str) for name in names)):
        raise _metadata_error(f"does not list the channels of layer {key!r}")
    if len(names) != count:
        raise _metadata_error(
            f"does not match 'layers': it lists {len(names)} channel(s) for layer {key!r}, which has {count}"
        )
    if info.get("short_names") is None:
        raise _metadata_error(f"has no 'short_names' for layer {key!r}")
    shorts = [short_channel_name(name) for name in names]
    if info["short_names"] != shorts:
        raise _metadata_error(f"contradicts itself: 'channels' and 'short_names' of layer {key!r} differ")
    return shorts


def _to_float32(tensor: torch.Tensor, key: str) -> torch.Tensor:
    """Layer values as float32, with a warning when integer or float64 values may not fit exactly."""
    if tensor.dtype == torch.float32:
        return tensor
    # Compared before the conversion, which would round 2^24 + 1 down to the limit.
    # Inf and NaN convert exactly.
    values = tensor.to(torch.float64)
    if ((values.abs() > FLOAT32_EXACT_LIMIT) & values.isfinite()).any():
        debug_log(logger, "warning",
                  f"Layer '{key}' has values beyond 2^24 ({FLOAT32_EXACT_LIMIT}), which float32 outputs may round: "
                  "nearby IDs can become equal")
    return tensor.to(torch.float32)


class LoadExrLayerByName:
    """
    The Load EXR Layer by Name node selects one layer, or one channel of a layer, from an EXR layer dictionary.
    It works like Nuke's Shuffle node. A name that does not select exactly one layer or channel raises an error.
    """

    # Class variables to store available layer names
    available_layers = ["none"]

    def __init__(self):
        debug_log(logger, "debug", "Layer selector initialized", "load_exr_layer_by_name class initialized")

    @classmethod
    def INPUT_TYPES(cls):
        # debug_log(logger, "info", f"Available layers: {len(cls.available_layers)}",
        #          f"INPUT_TYPES called - available layers: {cls.available_layers}")
        return {
            "required": {
                "layers": ("LAYERS",),
                "layer_name": ("STRING", {
                    "default": "none",
                    "multiline": False,
                    "description": "Name of the layer to extract from the EXR, '<layer>_alpha' for its alpha, or '<layer>.<channel>' for one channel (needs metadata). You can find layer names in the metadata output of the Load EXR node."
                })
            },
            "optional": {
                "conversion": (["Auto", "To RGB", "To Mask"], {
                    "default": "Auto"
                }),
                "metadata": ("STRING", {
                    "forceInput": True,
                    "tooltip": "The metadata output of the EXR loader that gives 'layers'. It holds the channel names, so any channel can be selected as '<layer>.<channel>'."
                })
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "mask")
    FUNCTION = "process_layer"
    CATEGORY = "Image/EXR"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("NaN")  # Always execute

    def process_layer(self, layers: dict[str, torch.Tensor], layer_name: str,
                     conversion: str = "Auto", metadata: str | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Extract one layer, or one channel of a layer, from the layers dictionary.

        Args:
            layers: Layer keys to tensors, [B, H, W] for 1 channel or [B, H, W, C]
            layer_name: A layer key, '<key>_alpha' or '<key>.<channel>' (see resolve_layer_name);
                "none" or "" gives placeholder outputs
            conversion: Auto (image and mask), To RGB (image only) or To Mask (mask only)
            metadata: The loader's metadata JSON, which names each layer's channels; None when not connected

        Returns:
            Tuple containing (image, mask) tensors, both float32. An output the selection
            does not fill is a [1, 1, 1, 3] or [1, 1, 1] placeholder of zeros.

        Raises:
            ValueError: the name does not select exactly one layer or channel, or the metadata
                is not valid or does not match the layers
        """
        if DEBUG_MODE == "verbose":
            for layer_key, layer_tensor in layers.items():
                debug_log(logger, "info", "", f"Layer '{layer_key}' has shape {layer_tensor.shape} and type {layer_tensor.dtype}")

        # Update the class variable with available layer names
        self.__class__.available_layers = ["none", *sorted(layers)]

        channels = _layer_channels(layers, metadata)
        image, mask = torch.zeros((1, 1, 1, 3)), torch.zeros((1, 1, 1))
        if not layer_name or layer_name == "none":
            debug_log(logger, "warning", "No layer specified", "No layer specified, returning empty tensors")
            return (image, mask)

        key, index = resolve_layer_name(layers, channels, layer_name)
        if key != layer_name:
            # An alias, a channel, or a key spelled in another case: say what was taken.
            selected = f"layer '{key}'" if index is None else f"channel {index + 1} of layer '{key}'"
            debug_log(logger, "info", f"Layer name '{layer_name}' selects {selected}")

        tensor = layers[key]
        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(3)
        if tensor.ndim != 4 or tensor.shape[3] == 0:
            raise ValueError(f"Layer {key!r} has an unsupported shape: {tuple(layers[key].shape)}")
        if index is not None:
            tensor = tensor[..., index:index + 1]
        count = tensor.shape[3]
        if count > 4:
            message = f"Layer '{key}' has {count} channels and the outputs hold at most the first 4."
            if metadata is None:
                message += f" Select the others one at a time as '{key}.<channel>', which needs the 'metadata' input."
            else:
                # '<key>.<channel>' selects the layer of that name, if there is one, and not the channel.
                others = channels[key][4:]
                hidden = [name for name in others if f"{key}.{name}" in layers]
                reachable = [f"'{key}.{name}'" for name in others if name not in hidden]
                if reachable:
                    message += f" Select the others one at a time: {', '.join(reachable)}."
                if hidden:
                    message += f" Not selectable, because another layer has the same name: channel {', '.join(hidden)}."
            debug_log(logger, "warning", message)

        if conversion == "To Mask":
            planes = _to_float32(tensor[..., :3], key)
            mask = planes[..., 0] if count == 1 else planes.mean(dim=3)
        else:
            planes = _to_float32(tensor[..., :3 if conversion == "To RGB" else 4], key)
            if count == 1:
                image = planes.repeat(1, 1, 1, 3)
            elif count == 2:
                image = torch.cat([planes, torch.zeros_like(planes[..., :1])], dim=3)
            else:
                image = planes[..., :3]
            if conversion != "To RGB" and count != 2 and count != 3:
                mask = planes[..., 0 if count == 1 else 3]

        # Nodes downstream may call .view(), which a slice of a wider layer does not allow.
        return (image.contiguous(), mask.contiguous())

# Define a copy of the main class for cryptomatte layers
class CryptomatteLayer(LoadExrLayerByName):
    """
    The Cryptomatte Shamble node allows selecting a specific cryptomatte layer from an EXR dictionary.
    It is identical to the Load EXR Layer by Name node but filters for cryptomatte layers only.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "cryptomatte": ("CRYPTOMATTE",),
                "layer_name": ("STRING", {
                    "default": "none",
                    "multiline": False,
                    "description": "Name of the cryptomatte layer to extract. Look for names starting with 'crypto' in the metadata."
                })
            },
            "optional": {
                "preview_image": ("IMAGE", {
                    "description": "Connect the beauty/rendered image here to enable click-to-matte selection."
                }),
                "x_coord": ("INT", {
                    "default": -1,
                    "min": -1,
                    "max": 16384,
                    "step": 1,
                    "description": "X pixel coordinate for click-to-matte selection. Set to -1 to disable."
                }),
                "y_coord": ("INT", {
                    "default": -1,
                    "min": -1,
                    "max": 16384,
                    "step": 1,
                    "description": "Y pixel coordinate for click-to-matte selection. Set to -1 to disable."
                })
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "mask")
    FUNCTION = "process_cryptomatte"
    CATEGORY = "Image/EXR"
    OUTPUT_NODE = True

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("NaN")  # Always execute

    def process_cryptomatte(self, cryptomatte: dict[str, torch.Tensor], layer_name: str,
                            preview_image=None, x_coord: int = -1, y_coord: int = -1):
        """
        Extract a specific cryptomatte layer, optionally generating a matte mask
        from the object ID at a clicked pixel position.
        """
        empty_result = {"result": (torch.zeros((1, 1, 1, 3)), torch.zeros((1, 1, 1))), "ui": {}}

        if not cryptomatte or len(cryptomatte) == 0:
            debug_log(logger, "warning", "No cryptomatte layers available")
            return empty_result

        self.__class__.available_layers = ["none", *sorted(cryptomatte.keys())]

        # Resolve layer name with fuzzy matching
        layer_name = self._resolve_layer_name(cryptomatte, layer_name)
        if not layer_name:
            return empty_result

        layer_tensor = cryptomatte[layer_name]

        # Ensure image output is [1, H, W, 3] for IMAGE type compatibility
        image_output = self._ensure_rgb_output(layer_tensor)

        # Generate matte mask from click coordinates
        mask_output, selected_pixels = self._generate_matte_mask(layer_tensor, x_coord, y_coord)

        # Build UI data with preview image for click-to-matte JS widget
        ui_data = self._build_preview_ui(preview_image, mask_output, selected_pixels)

        return {"result": (image_output, mask_output), "ui": ui_data}

    def _resolve_layer_name(self, cryptomatte, layer_name):
        """Resolve a layer name against the cryptomatte dict with fuzzy matching."""
        if not layer_name or layer_name == "none":
            debug_log(logger, "warning", "No cryptomatte layer specified")
            return None

        if layer_name in cryptomatte:
            return layer_name

        original_name = layer_name

        # Case-insensitive match
        for key in cryptomatte:
            if key.lower() == layer_name.lower():
                debug_log(logger, "debug", f"Found cryptomatte '{key}' (case-insensitive)")
                return key

        # Partial match
        matches = sorted([k for k in cryptomatte if layer_name.lower() in k.lower()], key=len)
        if matches:
            debug_log(logger, "debug", f"Using closest cryptomatte match: '{matches[0]}'")
            return matches[0]

        # Hierarchical match
        for key in cryptomatte:
            if '.' in key:
                parts = key.split('.')
                if any(part.lower() == layer_name.lower() for part in parts):
                    debug_log(logger, "debug", f"Found hierarchical match: '{key}'")
                    return key

        # Fallback to first available
        debug_log(logger, "warning", f"Cryptomatte layer '{original_name}' not found")
        if cryptomatte:
            first = next(iter(cryptomatte.keys()))
            debug_log(logger, "debug", f"Using first available: '{first}'")
            return first
        return None

    @staticmethod
    def _ensure_rgb_output(layer_tensor):
        """Ensure tensor is [1, H, W, 3] for IMAGE type output."""
        if len(layer_tensor.shape) == 4:
            if layer_tensor.shape[0] > 1:
                layer_tensor = layer_tensor[0:1]
            channels = layer_tensor.shape[3]
            if channels == 3:
                return layer_tensor
            elif channels > 3:
                return layer_tensor[:, :, :, :3]
            else:
                return layer_tensor[:, :, :, :1].repeat(1, 1, 1, 3)
        elif len(layer_tensor.shape) == 3:
            return layer_tensor[0:1].unsqueeze(3).repeat(1, 1, 1, 3)
        return torch.zeros((1, 1, 1, 3))

    def _generate_matte_mask(self, layer_tensor, x_coord, y_coord):
        """
        Generate a matte mask from a cryptomatte layer by sampling the object ID
        hash at the given pixel and selecting all pixels with the same hash.

        Returns:
            Tuple of (mask_tensor [1, H, W], selected_pixel_count)
        """
        # Get spatial dimensions
        if len(layer_tensor.shape) == 4:
            height, width = layer_tensor.shape[1], layer_tensor.shape[2]
        elif len(layer_tensor.shape) == 3:
            height, width = layer_tensor.shape[1], layer_tensor.shape[2]
        else:
            return torch.zeros((1, 1, 1)), 0

        if x_coord < 0 or y_coord < 0:
            return torch.zeros((1, height, width)), 0

        x_clamped = min(max(x_coord, 0), width - 1)
        y_clamped = min(max(y_coord, 0), height - 1)

        debug_log(logger, "debug", f"Click-to-matte at ({x_clamped}, {y_clamped})")

        # Sample the cryptomatte hash at clicked pixel
        # Search across all ranks (batch dim) and ID channels (even indices)
        epsilon = 1e-6
        hash_value = None

        if len(layer_tensor.shape) == 4:
            num_ranks = layer_tensor.shape[0]
            num_channels = layer_tensor.shape[3]
            for b in range(num_ranks):
                for ch in range(0, num_channels, 2):
                    val = layer_tensor[b, y_clamped, x_clamped, ch].item()
                    if abs(val) > epsilon:
                        hash_value = val
                        break
                if hash_value is not None:
                    break
        else:
            val = layer_tensor[0, y_clamped, x_clamped].item()
            if abs(val) > epsilon:
                hash_value = val

        if hash_value is None:
            debug_log(logger, "debug", "No object at clicked position")
            return torch.zeros((1, height, width)), 0

        debug_log(logger, "debug", f"Sampled hash: {hash_value}")

        # Build mask: match hash across all ranks and ID channels
        match_mask = torch.zeros((1, height, width), dtype=torch.float32)

        if len(layer_tensor.shape) == 4:
            num_ranks = layer_tensor.shape[0]
            num_channels = layer_tensor.shape[3]
            for b in range(num_ranks):
                for ch in range(0, num_channels, 2):
                    channel_data = layer_tensor[b:b+1, :, :, ch]
                    channel_match = (torch.abs(channel_data - hash_value) < epsilon).float()
                    match_mask = torch.max(match_mask, channel_match)
        else:
            match_mask = (torch.abs(layer_tensor[0:1] - hash_value) < epsilon).float()

        selected = int(match_mask.sum().item())
        debug_log(logger, "debug", f"Matte mask: {selected} pixels selected")

        return match_mask, selected

    def _build_preview_ui(self, preview_image, mask_output, selected_pixels):
        """Save preview image as temp file and build UI data dict for JS."""
        if preview_image is None:
            return {}

        try:
            import folder_paths
            from PIL import Image

            frame = preview_image[0].cpu().numpy()
            height, width = frame.shape[0], frame.shape[1]

            # Convert to uint8 for preview
            preview_np = (np.clip(frame, 0.0, 1.0) * 255).astype(np.uint8)

            # Overlay zebra stripe pattern on selected matte pixels
            if selected_pixels > 0 and mask_output is not None:
                mask_np = mask_output[0].cpu().numpy()
                if mask_np.shape[0] == height and mask_np.shape[1] == width:
                    # Diagonal stripe pattern: (x + y) mod period < half_period
                    stripe_period = 6
                    yy, xx = np.mgrid[:height, :width]
                    stripe = ((xx + yy) % stripe_period) < (stripe_period // 2)
                    # Where mask is active: darken on dark stripes, lighten on light stripes
                    active = mask_np > 0.5
                    overlay = preview_np.astype(np.int16)
                    overlay[active & stripe] = np.clip(overlay[active & stripe] + 40, 0, 255)
                    overlay[active & ~stripe] = np.clip(overlay[active & ~stripe] - 40, 0, 255)
                    preview_np = overlay.astype(np.uint8)

            img = Image.fromarray(preview_np)
            temp_dir = folder_paths.get_temp_directory()
            filename = f"cryptomatte_preview_{id(self) % 100000:05d}.png"
            filepath = os.path.join(temp_dir, filename)
            img.save(filepath, compress_level=4)

            return {
                "preview_image": [{"filename": filename, "subfolder": "", "type": "temp"}],
                "image_width": [width],
                "image_height": [height],
                "selected_pixels": [selected_pixels],
            }
        except Exception as e:
            debug_log(logger, "warning", f"Preview save failed: {e}")
            return {}
