import os
import logging
import numpy as np
import torch
import OpenImageIO as oiio
import tifffile
from PIL import Image, ImageOps

from ..utils.ui_warnings import image_ui

# Import centralized logging setup
try:
    from ..utils.debug_utils import setup_logging
    setup_logging()
except ImportError:
    logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
TIFF_SIGNATURES = (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")  # TIFF and BigTIFF
SGILOG_PHOTOMETRICS = {32844: "LogL", 32845: "LogLuv"}  # TIFF PhotometricInterpretation

# EXIF orientation -> the numpy form of the Pillow transpose that
# ImageOps.exif_transpose applies for it, so both read paths orient alike.
ORIENTATIONS = {
    2: lambda a: a[:, ::-1],                      # FLIP_LEFT_RIGHT
    3: lambda a: a[::-1, ::-1],                   # ROTATE_180
    4: lambda a: a[::-1],                         # FLIP_TOP_BOTTOM
    5: lambda a: a.swapaxes(0, 1),                # TRANSPOSE
    6: lambda a: np.rot90(a, -1),                 # ROTATE_270
    7: lambda a: np.rot90(a, 2).swapaxes(0, 1),   # TRANSVERSE
    8: lambda a: np.rot90(a),                     # ROTATE_90
}


class ImageLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image_path": ("STRING", {
                    "default": "path/to/image.png",
                    "tooltip": "Full path to the image file"
                }),
                "normalize": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Min-max stretch the image to the 0-1 range (an image with one value everywhere stays "
                               "as stored) and clamp the mask to 0-1; off returns the values stored in the file"
                })
            },
            "hidden": {"node_id": "UNIQUE_ID"}
        }

    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("image", "mask", "metadata")
    FUNCTION = "load_regular_image"
    CATEGORY = "COCO Tools/Loaders"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("NaN")  # Always execute

    def load_regular_image(
        self, image_path: str, normalize: bool = False, node_id: str = None
    ) -> dict:
        """
        Main function to load and process a regular image (PNG, JPG, WebP, TIFF, ...).

        Returns the values stored in the file: integer samples divided by their
        type's maximum (a signed type by its positive maximum), float samples as
        stored. No colour conversion is applied.
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image path not found: {image_path}")

        try:
            loaded = self.load_high_bit_depth(image_path)
            if loaded is None:
                loaded = self.load_with_pillow(image_path)
            rgb_tensor, alpha_tensor, bit_depth = loaded

            # Apply min-max range normalization if requested
            if normalize:
                rgb_tensor = self.normalize_image(rgb_tensor)
                alpha_tensor = alpha_tensor.clamp(0, 1)

            # Prepare metadata
            metadata = {
                "file_path": image_path,
                "tensor_shape": tuple(rgb_tensor.shape),
                "format": os.path.splitext(image_path)[1].lower(),
                "bit_depth": bit_depth
            }

            return {"ui": image_ui(rgb_tensor), "result": (rgb_tensor, alpha_tensor, str(metadata))}

        except Exception as e:
            logger.error(f"Error loading image {image_path}: {e}")
            raise ValueError(f"Error loading image {image_path}: {e}") from e

    @classmethod
    def load_with_pillow(cls, image_path: str) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Read a file whose samples Pillow holds exactly: 8-bit images and most non-PNG/TIFF formats."""
        with Image.open(image_path) as img:
            # Preserve original format before any transforms
            original_format = img.format

            # Apply EXIF orientation
            img = ImageOps.exif_transpose(img)

            # Detect bit depth from original mode BEFORE RGB conversion
            original_mode = img.mode
            info = cls.detect_bit_depth(image_path, original_mode, original_format)
            bit_depth = info["bit_depth"]

            # Extract alpha channel before RGB conversion
            has_alpha = original_mode in ("RGBA", "LA", "PA")
            if has_alpha:
                alpha_tensor = cls.pil2tensor(img.split()[-1], 8).unsqueeze(0)

            # High bit depth grayscale modes — bypass PIL's destructive convert("RGB")
            if bit_depth > 8 and original_mode in ("I;16", "I;16B", "I;16L", "I", "F"):
                image_np = np.array(img)
                if image_np.ndim == 2:
                    image_np = np.stack([image_np, image_np, image_np], axis=-1)
                rgb_tensor = cls.pil2tensor_numpy(image_np, bit_depth)
            else:
                rgb_image = img.convert("RGB")
                rgb_tensor = cls.pil2tensor(rgb_image, bit_depth)

            # Default opaque alpha mask matching MASK format [B,H,W]
            if not has_alpha:
                alpha_tensor = torch.ones(1, rgb_tensor.shape[1], rgb_tensor.shape[2])

            return rgb_tensor, alpha_tensor, bit_depth

    @classmethod
    def load_high_bit_depth(cls, image_path: str):
        """
        Read a PNG or TIFF whose samples Pillow cannot hold exactly; None for any other file.

        Pillow reads 16-bit RGB and RGBA as 8-bit, misreads signed, 32-bit and
        packed (10-, 12-, 14-bit) integer TIFFs, and cannot open float RGB
        TIFFs. OpenImageIO reads 16-bit PNGs and every TIFF that is not 8-bit
        unsigned, as stored: it applies no colour conversion, and
        oiio:UnassociatedAlpha stops it multiplying colour by alpha. It misreads
        64-bit float TIFFs, so their samples come from tifffile.

        Returns (image [1,H,W,3], mask [1,H,W], bit depth) with the EXIF
        orientation applied. Raises ValueError for a file it cannot read
        exactly, rather than return other samples or leave it to Pillow.
        """
        with open(image_path, "rb") as f:
            header = f.read(26)
        is_png = header.startswith(PNG_SIGNATURE)
        tiff = None  # the TIFF header, read with tifffile
        if is_png:
            if len(header) < 26 or header[24] != 16:  # IHDR bit depth
                return None
            # Colour types 4 and 6 carry alpha. OpenImageIO also turns a tRNS
            # chunk into alpha; the Pillow path does not, so neither does this.
            file_has_alpha = bool(header[25] & 4)
        elif header[:4] in TIFF_SIGNATURES:
            tiff = cls.tiff_header(image_path)
            if tiff is not None and tiff[2] in SGILOG_PHOTOMETRICS:
                raise ValueError(
                    f"it is an SGILOG {SGILOG_PHOTOMETRICS[tiff[2]]} TIFF (log-encoded luminance), "
                    "which this loader does not read"
                )
            file_has_alpha = True  # OpenImageIO's alpha_channel follows ExtraSamples
        else:
            return None

        config = oiio.ImageSpec()
        config.attribute("oiio:UnassociatedAlpha", 1)
        image = oiio.ImageInput.open(image_path, config)
        if image is None:
            error = oiio.geterror()  # collect it, or OpenImageIO prints it at exit
            if is_png or (tiff is not None and (tiff[0] > 8 or tiff[1] != 1)):
                raise ValueError(f"OpenImageIO cannot read its high-bit-depth samples: {error}")
            return None  # an 8-bit TIFF: Pillow's, as before
        try:
            spec = image.spec()
            if spec.format == oiio.TypeUInt8 and not spec.channelformats:
                return None  # 8-bit unsigned (and 1-, 2- and 4-bit): Pillow reads these exactly
            shape = (spec.height, spec.width, spec.nchannels)
            orientation = spec.get_int_attribute("Orientation", 1)  # misses a PNG eXIf after IDAT
            alpha_channel = spec.alpha_channel  # -1 when there is none
            stored_bits = 0 if is_png else spec.get_int_attribute("oiio:BitsPerSample", 0)
            if spec.format == oiio.TypeDesc("double"):
                samples = None  # OpenImageIO misreads these; see read_float64_tiff
            else:
                samples = image.read_image(0, 0, 0, spec.nchannels, oiio.UNKNOWN)
                if samples is None:
                    raise ValueError(image.geterror() or "OpenImageIO could not read the pixels")
        finally:
            image.close()

        if samples is None:
            samples = cls.read_float64_tiff(image_path, shape)
            stored_bits = 64
        samples = np.asarray(samples).reshape(shape)
        values = cls.samples_to_float(samples, stored_bits)
        if is_png:
            orientation = cls.png_orientation(image_path, orientation)

        colour_channels = [c for c in range(values.shape[-1]) if c != alpha_channel]
        if len(colour_channels) < 3:
            colour_channels = colour_channels[:1] * 3  # greyscale
        orient = ORIENTATIONS.get(orientation, lambda a: a)
        colour = np.ascontiguousarray(orient(values[..., colour_channels[:3]]))
        rgb_tensor = torch.from_numpy(colour).unsqueeze(0)
        if alpha_channel >= 0 and file_has_alpha:
            alpha = np.ascontiguousarray(orient(values[..., alpha_channel]))
            alpha_tensor = torch.from_numpy(alpha).unsqueeze(0)
        else:
            alpha_tensor = torch.ones(1, rgb_tensor.shape[1], rgb_tensor.shape[2])
        return rgb_tensor, alpha_tensor, stored_bits or samples.dtype.itemsize * 8

    @staticmethod
    def tiff_header(image_path: str):
        """(BitsPerSample, SampleFormat, PhotometricInterpretation) of a TIFF's first image; None if tifffile cannot parse it."""
        try:
            with tifffile.TiffFile(image_path) as tiff:
                page = tiff.pages[0]
                return page.bitspersample, int(page.sampleformat), int(page.photometric)
        except Exception:  # the header is only a hint; any parse failure leaves the decision to OpenImageIO and Pillow, as before
            return None

    @staticmethod
    def read_float64_tiff(image_path: str, shape: tuple) -> np.ndarray:
        """
        The samples of a 64-bit float TIFF, (H, W, C), read with tifffile.

        OpenImageIO 3.2.3 misreads them: every tiled file and every one-row
        strip file comes back as zeros or denormals.
        """
        try:
            with tifffile.TiffFile(image_path) as tiff:
                page = tiff.pages[0]
                samples, axes, photometric = page.asarray(), page.axes, page.photometric
        except Exception as e:  # e.g. a compression tifffile needs imagecodecs for
            raise ValueError(f"tifffile cannot decode its 64-bit float samples: {e}") from e
        if axes == "YX":
            samples = samples[..., np.newaxis]
        elif axes == "SYX":  # planar
            samples = np.moveaxis(samples, 0, -1)
        supported = photometric in (tifffile.PHOTOMETRIC.MINISBLACK, tifffile.PHOTOMETRIC.RGB)
        if axes not in ("YX", "YXS", "SYX") or not supported or samples.shape != shape:
            raise ValueError(
                f"unsupported 64-bit float TIFF layout: axes {axes}, photometric {photometric!s}, "
                f"shape {samples.shape} (OpenImageIO: {shape})"
            )
        return samples

    @staticmethod
    def png_orientation(image_path: str, fallback: int) -> int:
        """
        The EXIF orientation ImageOps.exif_transpose would apply to a PNG; ``fallback`` if Pillow cannot read the file.

        OpenImageIO misses an eXIf chunk after IDAT; Pillow finds it. Pillow's
        PNG getexif() decodes the image only when no eXIf chunk came before
        IDAT, to look for one after it. ``fallback`` is OpenImageIO's
        orientation, for a file over Pillow's decompression-bomb limit or one
        Pillow rejects and libpng accepts.
        """
        try:
            with Image.open(image_path) as img:
                return img.getexif().get(0x0112, 1)
        except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
            return fallback

    @staticmethod
    def samples_to_float(samples: np.ndarray, stored_bits: int = 0) -> np.ndarray:
        """
        Stored samples as float32: integers over their type's maximum (signed: positive maximum), floats as stored.

        ``stored_bits`` is a TIFF's BitsPerSample when narrower than the array
        type. OpenImageIO widens 10-, 12- and 14-bit codes to 16 bits as
        floor(code * M / m) for type maxima m and M, so round(value * m / M)
        gives the code back. Those codes are a bit stream, the same in little-
        and big-endian files.
        """
        if 0 < stored_bits < samples.dtype.itemsize * 8:
            if samples.dtype.kind != "u":
                kind = "signed" if samples.dtype.kind == "i" else "float"
                raise ValueError(f"OpenImageIO does not read {stored_bits}-bit {kind} samples correctly")
            if stored_bits % 8 == 0:  # 24-bit
                raise ValueError(
                    f"OpenImageIO reads {stored_bits}-bit integer samples as different codes "
                    "in little- and big-endian files"
                )
            widest, maximum = np.iinfo(samples.dtype).max, 2**stored_bits - 1
            samples = (samples.astype(np.uint64) * maximum + widest // 2) // widest
        elif samples.dtype.kind in "ui":
            maximum = np.iinfo(samples.dtype).max
        elif samples.dtype.kind == "f":
            return samples.astype(np.float32, copy=False)
        else:
            raise ValueError(f"Unsupported sample type {samples.dtype}")
        # Codes and maxima up to 2**24 are exact in float32, so one float32
        # division rounds correctly. Wider ones are not; divide those in
        # float64 and round to float32 once.
        work = np.float32 if maximum <= 2**24 else np.float64
        scaled = samples.astype(work) / work(maximum)
        return scaled.astype(np.float32, copy=False)

    @staticmethod
    def normalize_image(image: torch.Tensor) -> torch.Tensor:
        """
        Normalize a tensor to the 0-1 range via min-max stretching.
        Returns the image unchanged if all values are identical.
        """
        min_val, max_val = image.min(), image.max()
        if min_val == max_val:
            return image
        return (image - min_val) / (max_val - min_val)

    @staticmethod
    def detect_bit_depth(image_path: str, original_mode: str = None, original_format: str = None) -> dict:
        """
        Detect the bit depth of an image from its original mode before any conversion.
        """
        mode_to_bit_depth = {
            "1": 1, "L": 8, "P": 8, "RGB": 8, "RGBA": 8,
            "LA": 8, "PA": 8,
            "I;16": 16, "I;16B": 16, "I;16L": 16,
            "I": 32, "F": 32
        }

        if original_mode is not None:
            mode = original_mode
            fmt = original_format
        else:
            with Image.open(image_path) as img:
                mode = img.mode
                fmt = img.format

        bit_depth = mode_to_bit_depth.get(mode, 8)
        return {"bit_depth": bit_depth, "mode": mode, "format": fmt}

    @staticmethod
    def pil2tensor(image: Image.Image, bit_depth: int) -> torch.Tensor:
        """
        Convert a PIL Image to a PyTorch tensor, scaled to the 0-1 range.
        """
        image_np = np.array(image)
        if bit_depth == 8:
            image_tensor = torch.from_numpy(image_np.astype(np.float32) / 255.0)
        elif bit_depth == 16:
            image_tensor = torch.from_numpy(image_np.astype(np.float32) / 65535.0)
        elif bit_depth == 32:
            image_tensor = torch.from_numpy(image_np.astype(np.float32))
        else:
            logger.warning(f"Unsupported bit depth: {bit_depth}. Defaulting to 8-bit normalization.")
            image_tensor = torch.from_numpy(image_np.astype(np.float32) / 255.0)

        # Add a batch dimension if not present
        if len(image_tensor.shape) == 3:
            image_tensor = image_tensor.unsqueeze(0)

        return image_tensor

    @staticmethod
    def pil2tensor_numpy(image_np: np.ndarray, bit_depth: int) -> torch.Tensor:
        """Convert a numpy array to a PyTorch tensor, scaled to 0-1 range based on bit depth."""
        if bit_depth == 16:
            image_tensor = torch.from_numpy(image_np.astype(np.float32) / 65535.0)
        elif bit_depth == 32:
            # PIL "I" mode stores int32 values; scale by dtype max to get 0-1 range
            if np.issubdtype(image_np.dtype, np.integer):
                max_val = np.iinfo(image_np.dtype).max
                image_tensor = torch.from_numpy(image_np.astype(np.float32) / max_val)
            else:
                image_tensor = torch.from_numpy(image_np.astype(np.float32))
        else:
            image_tensor = torch.from_numpy(image_np.astype(np.float32) / 255.0)

        if len(image_tensor.shape) == 3:
            image_tensor = image_tensor.unsqueeze(0)

        return image_tensor
