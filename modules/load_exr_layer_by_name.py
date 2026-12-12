import json
import os
import torch
import numpy as np
import logging
from urllib.parse import quote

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

from ..utils.exr_crypto import LAYER_GROUP_SUFFIX, entry_keys, type_of_entry
from ..utils.exr_layers import resolve_layer_name, short_channel_name

# float32 holds every integer up to this one exactly.
FLOAT32_EXACT_LIMIT = 2**24


def _metadata_error(problem: str, source: str = "layers") -> ValueError:
    return ValueError(f"The 'metadata' input {problem}. Connect the 'metadata' output of the EXR loader that gives '{source}'.")


def _metadata_table(metadata: str, table: str, source: str = "layers") -> dict:
    """The object under ``table`` in the metadata JSON of the loader that gives this node's ``source`` input."""
    try:
        parsed = json.loads(metadata)
    except (TypeError, ValueError) as error:
        raise _metadata_error(f"is not valid JSON ({error})", source) from error
    found = parsed.get(table) if isinstance(parsed, dict) else None
    if not isinstance(found, dict):
        raise _metadata_error(f"has no '{table}'", source)
    return found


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
    layer_info = _metadata_table(metadata, "layer_info")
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
                    "tooltip": "Name of the layer to extract from the EXR, '<layer>_alpha' for its alpha, or '<layer>.<channel>' for one channel (needs metadata). Load EXR's 'layer names' output lists the layers."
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


def _cryptomatte_type(cryptomatte: dict[str, torch.Tensor], key: str, types: dict | None) -> tuple[str, dict[str, str]]:
    """The type that ``key`` belongs to, and its manifest ({} when there is none).

    ``types`` is the ``cryptomatte`` table of the loader's metadata, or None
    when that is not connected: the type then follows from the dict's keys.
    Metadata that has no such type, or another number of levels than the
    type's tensor, raises a ValueError.
    """
    if types is None:
        return type_of_entry(key, cryptomatte), {}
    for name, info in types.items():
        info = info if isinstance(info, dict) else {}
        levels, manifest = info.get("levels"), info.get("manifest")
        if not (isinstance(levels, list) and all(isinstance(level, int) for level in levels)
                and (manifest is None or isinstance(manifest, dict))):
            raise _metadata_error(f"does not describe the levels and manifest of cryptomatte {name!r}", "cryptomatte")
        if key not in entry_keys(name, levels, bool(info.get("preview_channels"))):
            continue
        group = cryptomatte.get(name + LAYER_GROUP_SUFFIX)
        count = 0 if group is None else group.shape[-1]
        if count != 4 * len(levels):
            raise _metadata_error(
                f"does not match 'cryptomatte': it lists {len(levels)} level(s) of 4 channels for {name!r}, "
                f"which has {count} channels", "cryptomatte"
            )
        return name, manifest or {}
    raise _metadata_error(f"has no cryptomatte with a {key!r} layer, only {sorted(types)}", "cryptomatte")


def _picked_id(group: torch.Tensor, x: int, y: int) -> int | None:
    """The ID with the highest coverage at pixel (x, y) of the first frame, as int32 bits; None if no object is there.

    The specification stores the ranks in order of coverage, but not every
    renderer does: in img/cryptomatte/cornellBox rank 0 can hold 7% of a pixel
    and rank 1 the other 93%. Equal coverages go to the first rank. An ID of 0
    (or -0.0) is no object, whatever its coverage.
    """
    ids = group[0, y, x, 0::2].view(torch.int32).tolist()
    coverages = group[0, y, x, 1::2].tolist()
    totals: dict[int, float] = {}
    for rank_id, coverage in zip(ids, coverages):
        if rank_id & 0x7FFFFFFF and coverage > 0:
            totals[rank_id] = totals.get(rank_id, 0.0) + coverage
    return max(totals, key=totals.get, default=None)


def _matte(group: torch.Tensor, picked: int) -> torch.Tensor:
    """[B, H, W]: each pixel's coverage by the ID with the int32 bits ``picked``, summed over every rank.

    IDs are hashes, so they are compared bit for bit: as numbers, many lie
    closer together, or closer to 0, than any tolerance.
    """
    mask = group.new_zeros(group.shape[:3])
    for rank in range(group.shape[3] // 2):
        is_other = group[..., 2 * rank].view(torch.int32) != picked
        mask += group[..., 2 * rank + 1].masked_fill(is_other, 0)
    return mask


class CryptomatteLayer(LoadExrLayerByName):
    """
    The Cryptomatte Layer node selects one cryptomatte layer and, for a clicked pixel, gives the matte of the object
    there: its exact coverage in every frame. Every layer of one cryptomatte type gives the same matte.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "cryptomatte": ("CRYPTOMATTE",),
                "layer_name": ("STRING", {
                    "default": "none",
                    "multiline": False,
                    "tooltip": "Name of the cryptomatte layer to extract. The names are in the loader's 'layer names' output, after 'crypto:'."
                })
            },
            "optional": {
                "preview_image": ("IMAGE", {
                    "tooltip": "Connect the beauty/rendered image here to enable click-to-matte selection. It must "
                               "be the same size as the cryptomatte, or a click selects another pixel."
                }),
                "x_coord": ("INT", {
                    "default": -1,
                    "min": -1,
                    "max": 16384,
                    "step": 1,
                    "tooltip": "X pixel coordinate for click-to-matte selection. Set to -1 to disable."
                }),
                "y_coord": ("INT", {
                    "default": -1,
                    "min": -1,
                    "max": 16384,
                    "step": 1,
                    "tooltip": "Y pixel coordinate for click-to-matte selection. Set to -1 to disable."
                }),
                "metadata": ("STRING", {
                    "forceInput": True,
                    "tooltip": "The metadata output of the EXR loader that gives 'cryptomatte'. Its manifest holds the object names, so the selected object is shown by name."
                })
            },
            "hidden": {"node_id": "UNIQUE_ID"}
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "mask")
    FUNCTION = "process_cryptomatte"
    CATEGORY = "Image/EXR"
    OUTPUT_NODE = True

    # The "ui" data for js/cryptomatte.js. Every run returns every key, each with a list: ComfyUI joins them by the
    # first run's keys when the node runs once per item of a list input.
    UI_KEYS = ("selected_object", "selected_pixels", "x_coord", "y_coord", "preview_image", "image_width", "image_height")

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("NaN")  # Always execute

    def process_cryptomatte(self, cryptomatte: dict[str, torch.Tensor], layer_name: str,
                            preview_image=None, x_coord: int = -1, y_coord: int = -1, metadata: str | None = None,
                            node_id: str | None = None):
        """
        Select a cryptomatte layer, and the matte of the object at a clicked pixel.

        Args:
            cryptomatte: The loader's cryptomatte keys to float32 [B, H, W, C] tensors
            layer_name: A whole key, in any case if that is unique; "none" or "" gives placeholder outputs
            preview_image: The image to show for clicking; its first frame is shown
            x_coord, y_coord: The clicked pixel, in the cryptomatte's own pixels; -1 for no click
            metadata: The loader's metadata JSON, which names the objects; None when not connected
            node_id: The node's id in the ComfyUI prompt, for the preview's file name; None outside ComfyUI

        Returns:
            The node's "ui" data and "result", (image, mask). The image [B, H, W, 3] is the first 3 channels of the
            layer. The mask [B, H, W] is the coverage, in every frame, of the object with the highest coverage at the
            clicked pixel of the first frame: 0 everywhere without a click or an object there.

        Raises:
            ValueError: the name does not select exactly one layer, or the metadata is not valid or does not
                describe that layer
        """
        types = None if metadata is None else _metadata_table(metadata, "cryptomatte", "cryptomatte")
        self.__class__.available_layers = ["none", *sorted(cryptomatte or ())]
        ui_data = {key: [] for key in self.UI_KEYS}
        if not layer_name or layer_name == "none":
            debug_log(logger, "warning", "No cryptomatte layer specified")
            return {"result": (torch.zeros((1, 1, 1, 3)), torch.zeros((1, 1, 1))), "ui": ui_data}
        if not cryptomatte:
            raise ValueError(f"No cryptomatte layer matches {layer_name!r}: the input holds no cryptomatte at all")

        key, _ = resolve_layer_name(cryptomatte, {}, layer_name)  # without channels, only whole keys match
        selected = cryptomatte[key]
        if selected.ndim != 4 or selected.shape[3] == 0:
            raise ValueError(f"Cryptomatte layer {key!r} has an unsupported shape: {tuple(selected.shape)}")
        type_name, manifest = _cryptomatte_type(cryptomatte, key, types)

        # As LoadExrLayerByName does: (c, c, c), (c0, c1, 0) or (c0, c1, c2). Only a preview has fewer than 4 channels.
        image = selected[..., :3]
        if image.shape[3] == 1:
            image = image.repeat(1, 1, 1, 3)
        elif image.shape[3] == 2:
            image = torch.cat([image, torch.zeros_like(image[..., :1])], dim=3)

        mask, selected_object = self._select_object(cryptomatte, type_name, selected.shape[:3], x_coord, y_coord, manifest)
        selected_pixels = int(torch.count_nonzero(mask[0]))
        if selected_object is not None:
            debug_log(logger, "info", f"Cryptomatte '{type_name}': selected {selected_object} at ({x_coord}, {y_coord}), "
                                      f"{selected_pixels} pixels in the first frame")

        ui_data.update(
            selected_object=[] if selected_object is None else [selected_object],
            selected_pixels=[selected_pixels],
            x_coord=[x_coord],
            y_coord=[y_coord],
            **self._build_preview_ui(preview_image, mask, selected_pixels, node_id)
        )
        # Nodes downstream may call .view(), which a slice of a wider layer does not allow.
        return {"result": (image.contiguous(), mask), "ui": ui_data}

    @staticmethod
    def _select_object(cryptomatte, type_name, shape, x, y, manifest):
        """
        The matte [B, H, W] of the object at pixel (x, y) of the first frame, and what to call the object: its
        manifest name, or its ID in hexadecimal. Without a click or an object there: zeros, and None.
        """
        nothing = torch.zeros(shape), None
        if x < 0 or y < 0:
            return nothing
        group = cryptomatte.get(type_name + LAYER_GROUP_SUFFIX)
        if group is None:
            debug_log(logger, "warning", f"Cryptomatte '{type_name}' has only a preview and no ID channels: the mask is empty")
            return nothing
        if group.dtype != torch.float32 or group.ndim != 4 or group.shape[3] % 4:
            raise ValueError(f"The IDs of cryptomatte {type_name!r} cannot be read: '{type_name}{LAYER_GROUP_SUFFIX}' must be "
                             f"float32 with 4 channels per level, not {group.dtype} {tuple(group.shape)}")
        height, width = group.shape[1:3]
        if x >= width or y >= height:
            debug_log(logger, "warning", f"Pixel ({x}, {y}) is outside the {width}x{height} cryptomatte: the mask is empty")
            return nothing
        picked = _picked_id(group, x, y)
        if picked is None:
            message = f"Cryptomatte '{type_name}' has no object at ({x}, {y}) of the first frame: the mask is empty"
            if not group[0].any():
                message += ". That frame has no objects at all; is it missing?"
            debug_log(logger, "warning", message)
            return nothing
        hex_id = f"{picked & 0xFFFFFFFF:08x}"
        # Two names can share an ID, and then nothing tells the objects apart.
        names = [name for name, manifest_id in manifest.items() if manifest_id == hex_id]
        return _matte(group, picked), ", ".join(names) or hex_id

    def _build_preview_ui(self, preview_image, mask_output, selected_pixels, node_id):
        """Save preview image as temp file and build UI data dict for JS."""
        if preview_image is None:
            return {}
        # Width x height, as users write it.
        size, mask_size = ("x".join(map(str, reversed(tensor.shape[1:3]))) for tensor in (preview_image, mask_output))
        if size != mask_size:
            debug_log(logger, "warning", f"The preview_image is {size} but the cryptomatte is {mask_size}: a click on the "
                                         "preview selects another pixel of the cryptomatte. Connect an image of the same size")

        try:
            import folder_paths
            from PIL import Image

            frame = preview_image[0].cpu().numpy()
            height, width = frame.shape[0], frame.shape[1]

            # Convert to uint8 for preview
            preview_np = (np.clip(frame, 0.0, 1.0) * 255).astype(np.uint8)

            # Overlay zebra stripe pattern on selected matte pixels
            if selected_pixels > 0:
                mask_np = mask_output[0].cpu().numpy()
                if mask_np.shape[0] == height and mask_np.shape[1] == width:
                    # Diagonal stripe pattern: (x + y) mod period < half_period
                    stripe_period = 6
                    yy, xx = np.mgrid[:height, :width]
                    stripe = ((xx + yy) % stripe_period) < (stripe_period // 2)
                    # Where mask is active: darken on dark stripes, lighten on light stripes
                    active = mask_np > 0
                    overlay = preview_np.astype(np.int16)
                    overlay[active & stripe] = np.clip(overlay[active & stripe] + 40, 0, 255)
                    overlay[active & ~stripe] = np.clip(overlay[active & ~stripe] - 40, 0, 255)
                    preview_np = overlay.astype(np.uint8)

            img = Image.fromarray(preview_np)
            temp_dir = folder_paths.get_temp_directory()
            # One file per node. A node in a subgraph has colons in its id; quote() keeps different ids different.
            name = f"object-{id(self)}" if node_id is None else quote(str(node_id), safe="")
            filename = f"cryptomatte_preview_{name}.png"
            filepath = os.path.join(temp_dir, filename)
            img.save(filepath, compress_level=4)

            return {
                "preview_image": [{"filename": filename, "subfolder": "", "type": "temp"}],
                "image_width": [width],
                "image_height": [height],
            }
        except Exception as e:
            debug_log(logger, "warning", f"Preview save failed: {e}")
            return {}
