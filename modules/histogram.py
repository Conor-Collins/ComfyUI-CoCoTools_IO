import numpy as np
import logging

try:
    from ..utils.debug_utils import setup_logging
    setup_logging()
except ImportError:
    logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)

try:
    from ..utils.debug_utils import debug_log
except ImportError:
    def debug_log(logger, level, simple_msg, verbose_msg=None, **kwargs):
        getattr(logger, level.lower())(simple_msg)

from comfy_api.latest import io


class HistogramNode(io.ComfyNode):
    """Computes and displays histogram data from IMAGE tensors."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="HistogramNode",
            display_name="CoCo Histogram",
            description="Displays an interactive histogram of image tonal distribution with per-channel statistics.",
            category="COCO Tools/Analysis",
            is_output_node=True,
            inputs=[
                io.Image.Input("image", tooltip="Image tensor to analyze"),
                io.Int.Input("num_bins", default=256, min=32, max=1024, tooltip="Number of histogram bins"),
            ],
            outputs=[],
        )

    @classmethod
    def execute(cls, image, num_bins=256) -> io.NodeOutput:
        try:
            frame = image[0].float().cpu().numpy()
            height, width, original_channels = frame.shape
            rgb, alpha = _rgb_and_alpha(frame)
            shown = rgb if alpha is None else np.dstack([rgb, alpha])

            # NaN and infinity fit in no bin, and JSON has no such numbers.
            finite_values = _finite(shown)
            if finite_values.size:
                data_min = float(finite_values.min())
                data_max = float(finite_values.max())
                data_range = [round(data_min, 6), round(data_max, 6)]
            else:
                data_min, data_max = 0.0, 1.0
                data_range = None
            bin_range = (min(data_min, 0.0), max(data_max, 1.0))

            # Integer files hold only values from 0 to 1.
            is_integer_range = finite_values.size == shown.size and data_min >= 0.0 and data_max <= 1.0
            bit_depth = _estimate_bit_depth(rgb) if is_integer_range else 32

            result = {
                "image_info": {
                    "width": width,
                    "height": height,
                    "channels": original_channels,
                    "batch_size": int(image.shape[0]),
                    "data_range": data_range,
                    "bit_depth": bit_depth,
                }
            }

            planes = {"red": rgb[:, :, 0], "green": rgb[:, :, 1], "blue": rgb[:, :, 2]}
            if alpha is not None:
                planes["alpha"] = alpha

            stats = {}
            for name, plane in planes.items():
                ch = _finite(plane)
                counts, bin_edges = _bin_counts(ch, num_bins, bin_range)
                result[name] = counts.tolist()
                stats[name] = _compute_channel_stats(ch, height * width)

            result["bins"] = [round(float(b), 6) for b in bin_edges]

            # No luminance falls outside the bins: each lies between its pixel's lowest and highest
            # channel, because the weights add up to exactly 1 in float64, and float64's rounding
            # errors are far below float32's.
            finite_rgb = rgb[np.isfinite(rgb).all(axis=2)].astype(np.float64)
            lum = (finite_rgb @ (0.2126, 0.7152, 0.0722)).astype(np.float32)
            lum_counts, _ = _bin_counts(lum, num_bins, bin_range)
            result["luminance"] = lum_counts.tolist()
            stats["luminance"] = _compute_channel_stats(lum, height * width)

            if alpha is None:
                result["alpha"] = None
                stats["alpha"] = None

            result["stats"] = stats

            debug_log(logger, "debug",
                      f"Histogram computed: {width}x{height}, {original_channels}ch, range=[{data_min:.4f}, {data_max:.4f}]")

            return io.NodeOutput(ui={"histogram_data": [result]})

        except Exception as e:
            debug_log(logger, "error", "Histogram computation failed", f"Error computing histogram: {e!s}")
            raise

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return float("NaN")


def _finite(values):
    """The values that are not NaN or infinity, as a flat array."""
    return values[np.isfinite(values)]


def _bin_counts(values, num_bins, bin_range):
    """np.histogram, also for a range too wide for the differences between float32 values."""
    if bin_range[1] - bin_range[0] > float(np.finfo(np.float32).max):
        values = values.astype(np.float64)
    return np.histogram(values, bins=num_bins, range=bin_range)


def _rgb_and_alpha(frame):
    """The (H, W, 3) colour of an (H, W, C) image, and its (H, W) alpha or None.

    One channel is grey, and two are grey and alpha: the grey goes to red, green and blue.
    """
    channels = frame.shape[2]
    if channels < 3:
        alpha = frame[:, :, 1] if channels == 2 else None
        return np.repeat(frame[:, :, :1], 3, axis=2), alpha
    return frame[:, :, :3], frame[:, :, 3] if channels > 3 else None


def _estimate_bit_depth(rgb):
    """The bit depth of an image file the colour values from 0 to 1 could have come from.

    None when every value is the same one 16-bit level, which every depth can hold; 8 or 16
    when every value is on a level of that many bits and they use more than one level; 32
    (float) otherwise, including values that differ but all round to one level. Large images
    are judged on a sample, and their lowest and highest values.
    """
    flat = rgb.ravel()
    lowest, highest = flat.min(), flat.max()
    max_samples = 100000
    if len(flat) > max_samples:
        indices = np.linspace(0, len(flat) - 1, max_samples, dtype=int)
        flat = np.concatenate([flat[indices], [lowest, highest]])
    # Scaled in float32, a value near 1 would be up to 0.002 off its 16-bit level.
    flat = flat.astype(np.float64)

    on_one_level = False
    for bits in (8, 16):
        scaled = flat * (2**bits - 1)
        levels = np.round(scaled)
        if np.max(np.abs(scaled - levels)) < 0.01:
            if levels.min() < levels.max():
                return bits
            on_one_level = bits == 16
    return None if on_one_level and lowest == highest else 32


def _compute_channel_stats(channel_data, total_pixels):
    """Statistics of a channel's finite values; None for each if there are none.

    ``non_finite`` is how many of the channel's ``total_pixels`` values were left out.
    """
    non_finite = total_pixels - channel_data.size
    if not channel_data.size:
        names = ("min", "max", "mean", "median", "stddev", "p5", "p95", "clip_low", "clip_high")
        return {**dict.fromkeys(names), "non_finite": non_finite}
    # float32 overflows when it squares a large value.
    channel_data = channel_data.astype(np.float64)
    return {
        "min": round(float(np.min(channel_data)), 6),
        "max": round(float(np.max(channel_data)), 6),
        "mean": round(float(np.mean(channel_data)), 6),
        "median": round(float(np.median(channel_data)), 6),
        "stddev": round(float(np.std(channel_data)), 6),
        "p5": round(float(np.percentile(channel_data, 5)), 6),
        "p95": round(float(np.percentile(channel_data, 95)), 6),
        "clip_low": round(float(np.mean(channel_data <= 0.0) * 100), 2),
        "clip_high": round(float(np.mean(channel_data >= 1.0) * 100), 2),
        "non_finite": non_finite,
    }
