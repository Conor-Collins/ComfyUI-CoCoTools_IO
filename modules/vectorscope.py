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

SRGB_TO_XYZ = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
])

# How far from neutral to put a colour whose saturation is infinite: any distance well outside the scope.
BEYOND = 1000.0


def _convert_ycbcr(pixels):
    """RGB pixels to Rec.709 (Cb, Cr); RGB from 0 to 1 gives -0.5 to 0.5."""
    r, g, b = pixels.T
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return (b - y) / 1.8556, (r - y) / 1.5748


def _convert_hsv(pixels):
    """RGB pixels to HSV hue and saturation, as a point in the unit disc with red at (1, 0).

    Negative values give saturations above 1. Without a positive channel the
    saturation has no finite value: those colours go BEYOND the disc, at their hue.
    """
    r, g, b = pixels.T
    max_c = pixels.max(axis=1)
    chroma = max_c - pixels.min(axis=1)
    has_hue = chroma > 0
    divisor = np.where(has_hue, chroma, 1.0)
    sextant = np.select(
        [max_c == r, max_c == g],
        [(g - b) / divisor, 2.0 + (b - r) / divisor],
        4.0 + (r - g) / divisor,
    )
    hue = sextant * (np.pi / 3.0)
    saturation = np.divide(chroma, max_c, out=np.full_like(chroma, BEYOND), where=max_c > 0)
    saturation[~has_hue] = 0.0
    return saturation * np.cos(hue), saturation * np.sin(hue)


def _convert_cie_xy(pixels):
    """Linear sRGB pixels to CIE 1931 (x, y).

    Greys, black included, are at the white point. A colour with X+Y+Z <= 0 has
    no chromaticity: it goes BEYOND the diagram, in its direction from white.
    """
    r, g, b = pixels.T
    xyz = pixels @ SRGB_TO_XYZ.T
    total = xyz.sum(axis=1)
    white = SRGB_TO_XYZ.sum(axis=1)[:2] / SRGB_TO_XYZ.sum()
    from_white = xyz[:, :2] - white * total[:, None]
    divisor = np.where(total > 0, total, np.hypot(*from_white.T) / BEYOND)
    grey = (r == g) & (g == b)
    from_white[grey] = 0.0
    divisor[grey] = 1.0
    x, y = (white + from_white / divisor[:, None]).T
    return x, y


CONVERTERS = {
    "YCbCr": _convert_ycbcr,
    "HSV": _convert_hsv,
    "CIE xy": _convert_cie_xy,
}

# The colours that js/vectorscope.js marks on the scope. They go through the same
# converter as the pixels, so a mark is always where that colour's dots are.
GUIDE_COLOURS = {
    # 75% colour bars. The skin-tone line has the hue of the mean of the ColorChecker's dark skin
    # (115, 82, 68) and light skin (194, 150, 130) patches in sRGB. That is 122.8 degrees, next to the
    # customary 123. The NTSC I axis, where the 123 comes from, is at 130.5 degrees in Rec.709 CbCr.
    "YCbCr": {
        "R": (0.75, 0.0, 0.0),
        "Y": (0.75, 0.75, 0.0),
        "G": (0.0, 0.75, 0.0),
        "C": (0.0, 0.75, 0.75),
        "B": (0.0, 0.0, 0.75),
        "M": (0.75, 0.0, 0.75),
        "Skin": (154.5 / 255, 116 / 255, 99 / 255),
    },
    "HSV": {},
    "CIE xy": {
        "R": (1.0, 0.0, 0.0),
        "G": (0.0, 1.0, 0.0),
        "B": (0.0, 0.0, 1.0),
    },
}


def _colour(frame):
    """The (H, W, 3) colour of an (H, W, C) image: one channel is grey, and two are grey and alpha."""
    if frame.shape[2] < 3:
        return np.repeat(frame[:, :, :1], 3, axis=2)
    return frame[:, :, :3]


def _positions(pixels, color_model):
    """Scope positions of (N, 3) RGB pixels, as rounded x and y lists."""
    x, y = CONVERTERS[color_model](np.asarray(pixels, dtype=np.float64).reshape(-1, 3))
    return np.round(x, 4).tolist(), np.round(y, 4).tolist()


class VectorscopeNode(io.ComfyNode):
    """Visualizes color distribution on a circular chromaticity display."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="VectorscopeNode",
            display_name="CoCo Vectorscope",
            description="Displays a vectorscope visualization of image color distribution with selectable color models.",
            category="COCO Tools/Analysis",
            is_output_node=True,
            inputs=[
                io.Image.Input("image", tooltip="Image tensor to analyze"),
                io.Combo.Input("color_model", options=["YCbCr", "HSV", "CIE xy"], default="YCbCr", tooltip=(
                    "YCbCr: Rec.709 Cb and Cr, like a video vectorscope. Expects display-encoded values, such as sRGB or Rec.709 video. "
                    "HSV: hue and saturation of the values as they are. "
                    "CIE xy: chromaticity. Expects linear sRGB (Rec.709 primaries); other colour spaces land in the wrong place."
                )),
                io.Int.Input("sample_count", default=50000, min=5000, max=200000, tooltip="Maximum number of scatter points"),
            ],
            outputs=[],
        )

    @classmethod
    def execute(cls, image, color_model="YCbCr", sample_count=50000) -> io.NodeOutput:
        try:
            frame = image[0].float().cpu().numpy()
            height, width, channels = frame.shape
            pixels = _colour(frame).reshape(-1, 3)

            # A colour with NaN or infinity has no position, and JSON has no such numbers.
            finite = np.isfinite(pixels).all(axis=1)
            non_finite_count = int(finite.size - np.count_nonzero(finite))
            if non_finite_count:
                pixels = pixels[finite]

            total_pixels = pixels.shape[0]
            if total_pixels > sample_count:
                indices = np.linspace(0, total_pixels - 1, sample_count, dtype=int)
                pixels = pixels[indices]

            x_coords, y_coords = _positions(pixels, color_model)
            guides = GUIDE_COLOURS[color_model]
            (neutral_x,), (neutral_y,) = _positions((1.0, 1.0, 1.0), color_model)

            result = {
                "color_model": color_model,
                "x_coords": x_coords,
                "y_coords": y_coords,
                "point_count": len(x_coords),
                "non_finite_count": non_finite_count,
                "neutral": [neutral_x, neutral_y],
                "guides": dict(zip(guides, zip(*_positions(list(guides.values()), color_model)))),
                "image_info": {
                    "width": width,
                    "height": height,
                    "channels": channels,
                    "batch_size": int(image.shape[0]),
                },
            }

            debug_log(logger, "debug",
                      f"Vectorscope computed: {width}x{height}, {color_model}, {len(x_coords)} points")

            return io.NodeOutput(ui={"vectorscope_data": [result]})

        except Exception as e:
            debug_log(logger, "error", "Vectorscope computation failed", f"Error computing vectorscope: {e!s}")
            raise

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return float("NaN")
