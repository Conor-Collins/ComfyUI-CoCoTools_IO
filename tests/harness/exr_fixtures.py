"""The EXR layouts of the T21 audit, written at test time (T23 design §4, ticket T27).

Each generator writes into the directory it is given (pytest's ``tmp_path``)
and returns the file's path, or an ``ExrSequence`` for a sequence. The file
names, layouts and headers are those of the audit's ``scripts/make_fixtures.py``
and ``scripts/seq_audit.py``; tests/test_exr_read.py pins each header. The
pixel values are the audit's too, except in two places changed on purpose so
that a wrong result cannot pass by accident (the audit's measurements still
reproduce):

- In ``seq`` and ``seq_sameres`` every channel differs and varies per pixel
  (the audit's were constant per layer, R = G = B), so a channel swap, flip
  or transpose shows. The first channel of each layer at pixel (0, 0) keeps
  the audit's value.
- The ``CryptoObject`` preview holds ``pattern_values(3)`` (the audit's was
  black); the rank channels and the manifest are unchanged.

- ``multipart_exr``: 7 parts, among them a 32x24 data window at (8, 4), a part
  with two layers (``spec``, ``coat``), a 2-channel ``uv``, a 4-channel
  ``N`` and an 80x60 overscan part at (-8, -6), all in a 64x48 display window.
- ``multipart_nobeautyfirst_exr``: the ``uv`` part first, the beauty second.
- ``layers_dotted_exr``: one part, 45 float channels with dotted layer names.
- ``dw_offset_exr`` / ``dw_overscan_exr``: a data window inside, or larger
  than, the 64x48 display window.
- ``mixed_types_exr``: half RGBA, float Z and a uint ``objectId`` holding 0,
  7, 16777217, 4294967295 and 123456789. ``uint32_only_exr``: one uint channel.
- ``crypto_object_exr``: a CryptoObject cryptomatte (3 rank levels, an inline
  manifest); ``crypto_object_truth()`` gives each object's coverage.
- ``seq_exrs``: frames 1-5 and 7; frame 2 has no ``spec``, frame 3 is cut to
  400 bytes, frame 4 is 32x24 and frame 6 is missing. ``seq_sameres_exrs``:
  frames 1-5 at one size, frame 2 without ``spec``. ``crypto_seq_exrs``:
  ``crypto_object`` and the same shifted right by 5 pixels.
- ``deep_exr``: a deep scanline file, 2 RGBAZ samples per pixel.
"""

from __future__ import annotations

import json
import struct
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .exr import ExrPart, write_exr
from .refs import import_reference

WIDTH, HEIGHT = 64, 48
DISPLAY_WINDOW = (0, 0, WIDTH, HEIGHT)
RGBA = ("R", "G", "B", "A")


def pattern_values(nchannels: int, height: int = HEIGHT, width: int = WIDTH) -> np.ndarray:
    """[H, W, C] float32: channel k holds 10*k plus a ramp in [0, 1), so a channel swap is unmistakable."""
    yy, xx = np.mgrid[0:height, 0:width]
    ramp = (yy * width + xx) / (height * width)
    return np.dstack([10.0 * k + ramp for k in range(nchannels)]).astype(np.float32)


def beauty_values(height: int = HEIGHT, width: int = WIDTH) -> np.ndarray:
    """RGBA [H, W, 4] float32 ramps with marked corners, HDR, negatives, NaN and +-Inf.

    Top-left is red with alpha 0, top-right green, bottom-left blue,
    bottom-right 100. Pixel (1, 1) is negative, (1, 2) holds 65504 and
    values below half's smallest normal, (2, 1) a NaN, (2, 2) +Inf and -Inf;
    alpha at (0, 1) is 1.5.
    """
    yy, xx = np.mgrid[0:height, 0:width]
    rgb = np.dstack([xx / (width - 1) * 4.0, yy / (height - 1) * 2.0, np.full((height, width), 0.18)])
    rgb = rgb.astype(np.float32)
    rgb[0, 0] = [1, 0, 0]
    rgb[0, -1] = [0, 1, 0]
    rgb[-1, 0] = [0, 0, 1]
    rgb[-1, -1] = [100, 100, 100]
    rgb[1, 1] = [-0.5, -2, 0]
    rgb[1, 2] = [65504, 1e-7, 6e-8]
    rgb[2, 1] = [np.nan, 0.5, 0.5]
    rgb[2, 2] = [np.inf, -np.inf, 0.5]
    alpha = np.clip(xx / (width - 1), 0, 1).astype(np.float32)[..., None]
    alpha[0, 0] = 0
    alpha[0, 1] = 1.5
    return np.concatenate([rgb, alpha], 2)


def object_ids(height: int = HEIGHT, width: int = WIDTH) -> np.ndarray:
    """[H, W] uint32 IDs: columns of 0, 7, 16777217 (2**24 + 1) and 4294967295, and 123456789 at (0, 0)."""
    ids = np.zeros((height, width), np.uint32)
    ids[:, 16:32] = 7
    ids[:, 32:48] = 16777217
    ids[:, 48:] = 4294967295
    ids[0, 0] = 123456789
    return ids


def depth_values(height: int = HEIGHT, width: int = WIDTH) -> np.ndarray:
    """[H, W] float32: 10 * x + 0.123456789."""
    return (np.mgrid[0:height, 0:width][1] * 10.0 + 0.123456789).astype(np.float32)


# ---------------------------------------------------------------- multi-part


def _multipart_parts() -> dict[str, ExrPart]:
    full = DISPLAY_WINDOW
    return {
        "beauty": ExrPart(beauty_values(), RGBA, "half", name="beauty"),
        "diffuse": ExrPart(
            pattern_values(3, 24, 32) + 100,
            ("diffuse.R", "diffuse.G", "diffuse.B"),
            "float",
            name="diffuse",
            origin=(8, 4),
            display_window=full,
        ),
        "specular": ExrPart(
            pattern_values(6) + 200,
            ("spec.R", "spec.G", "spec.B", "coat.R", "coat.G", "coat.B"),
            "float",
            name="specular",
        ),
        "uv": ExrPart(pattern_values(2) + 300, ("uv.u", "uv.v"), "float", name="uv"),
        "depth": ExrPart(pattern_values(1) + 400, ("Z",), "float", name="depth"),
        "normals": ExrPart(pattern_values(4) + 500, ("N.X", "N.Y", "N.Z", "N.W"), "float", name="normals"),
        "overscan_rgb": ExrPart(
            pattern_values(3, 60, 80) + 600,
            ("R", "G", "B"),
            "float",
            name="overscan_rgb",
            origin=(-8, -6),
            display_window=full,
        ),
    }


def multipart_exr(directory) -> Path:
    """7 parts: beauty (half RGBA), diffuse 32x24 at (8, 4), specular (spec + coat), uv, depth Z,
    normals N.XYZW, overscan_rgb 80x60 at (-8, -6). Display window 64x48."""
    return write_exr(Path(directory) / "multipart.exr", *_multipart_parts().values())


def multipart_nobeautyfirst_exr(directory) -> Path:
    """2 parts: uv (2 channels) first, the half RGBA beauty second."""
    parts = _multipart_parts()
    return write_exr(Path(directory) / "multipart_nobeautyfirst.exr", parts["uv"], parts["beauty"])


# ---------------------------------------------------------------- single part

LAYERS_DOTTED_CHANNELS = (
    "R", "G", "B", "A",
    "diffuse.R", "diffuse.G", "diffuse.B",
    "specular.R", "specular.G", "specular.B", "specular.A",
    "N.X", "N.Y", "N.Z", "P.x", "P.y", "P.z",
    "uv.u", "uv.v",
    "CITY SCENE.AO.R", "CITY SCENE.AO.G", "CITY SCENE.AO.B",
    "a.b.c.R", "a.b.c.G", "a.b.c.B",
    "mask.r", "mask.g", "mask.b",
    "depth.Z", "Z", "width", "horizon",
    "emission.R", "emission.G", "emission.B",
    "light01.R", "light01.G", "light01.B",
    "light02.R", "light02.G", "light02.B",
    "motion.x", "motion.y", "motion.z", "motion.w",
)  # fmt: skip


def layers_dotted_exr(directory) -> Path:
    """One part, 45 float channels (LAYERS_DOTTED_CHANNELS); channel k, in that order, holds 10*k + ramp."""
    part = ExrPart(pattern_values(len(LAYERS_DOTTED_CHANNELS)), LAYERS_DOTTED_CHANNELS, "float")
    return write_exr(Path(directory) / "layers_dotted.exr", part)


def dw_offset_exr(directory) -> Path:
    """Float RGBA, data window 32x24 at (10, 5) inside the 64x48 display window."""
    part = ExrPart(beauty_values(24, 32), RGBA, "float", origin=(10, 5), display_window=DISPLAY_WINDOW)
    return write_exr(Path(directory) / "dw_offset.exr", part)


def dw_overscan_exr(directory) -> Path:
    """Float RGBA, data window 80x64 at (-8, -8) around the 64x48 display window."""
    part = ExrPart(beauty_values(64, 80), RGBA, "float", origin=(-8, -8), display_window=DISPLAY_WINDOW)
    return write_exr(Path(directory) / "dw_overscan.exr", part)


def mixed_types_exr(directory) -> Path:
    """Half RGBA (``beauty_values``), float Z (``depth_values``) and uint objectId (``object_ids``)."""
    pixels = np.dstack([beauty_values(), depth_values(), object_ids()]).astype(np.float64)
    part = ExrPart(pixels, (*RGBA, "Z", "objectId"), ("half",) * 4 + ("float", "uint"))
    return write_exr(Path(directory) / "mixed_types.exr", part)


def uint32_only_exr(directory) -> Path:
    """One uint channel ``id`` holding ``object_ids``."""
    return write_exr(Path(directory) / "uint32_only.exr", ExrPart(object_ids()[..., None], ("id",), "uint"))


# ---------------------------------------------------------------- cryptomatte


def murmurhash3_32(key: bytes, seed: int = 0) -> int:
    """MurmurHash3 x86 32-bit, the hash cryptomatte names objects with."""
    c1, c2 = 0xCC9E2D51, 0x1B873593
    h, n = seed, len(key)
    for i in range(0, n - n % 4, 4):
        k = struct.unpack_from("<I", key, i)[0]
        k = (k * c1) & 0xFFFFFFFF
        k = ((k << 15) | (k >> 17)) & 0xFFFFFFFF
        k = (k * c2) & 0xFFFFFFFF
        h ^= k
        h = ((h << 13) | (h >> 19)) & 0xFFFFFFFF
        h = (h * 5 + 0xE6546B64) & 0xFFFFFFFF
    k = 0
    for i, byte in enumerate(key[n - n % 4 :]):
        k |= byte << (8 * i)
    if n % 4:
        k = (k * c1) & 0xFFFFFFFF
        k = ((k << 15) | (k >> 17)) & 0xFFFFFFFF
        k = (k * c2) & 0xFFFFFFFF
        h ^= k
    h ^= n
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & 0xFFFFFFFF
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & 0xFFFFFFFF
    h ^= h >> 16
    return h


def cryptomatte_id(name: str) -> tuple[int, float]:
    """An object's cryptomatte ID: the hash with exponent 0 or 255 avoided, and the float32 with those bits."""
    h = murmurhash3_32(name.encode())
    exponent = (h >> 23) & 0xFF
    if exponent in (0, 255):
        h ^= 1 << 23
    return h, struct.unpack("<f", struct.pack("<I", h))[0]


@dataclass(frozen=True)
class CryptomatteTruth:
    """What ``crypto_object_exr`` was built from.

    ``names[i]`` has the 32-bit hash ``hashes[i]``, written as the float32
    ``ids[i]``, and covers ``coverage[i]`` ([H, W]) of each pixel. Object 0 is
    the background ``bg``. ``regions[i]`` is the object's (x, y, w, h)
    rectangle; its rightmost column is shared 0.5 / 0.3 / 0.2 between the
    object, ``bg`` and the next object.
    """

    names: tuple[str, ...]
    hashes: tuple[int, ...]
    ids: np.ndarray
    coverage: np.ndarray
    regions: tuple[tuple[int, int, int, int], ...]


CRYPTO_TYPE_NAME = "CryptoObject"
CRYPTO_LEVELS = 3


def crypto_object_truth() -> CryptomatteTruth:
    """The objects of ``crypto_object_exr``: ``bg``, 4 with ordinary IDs, 3 with |ID| < 1e-6."""
    ordinary, tiny = [], []
    i = 0
    while len(ordinary) < 4 or len(tiny) < 3:
        name = f"obj_{i}"
        value = cryptomatte_id(name)[1]
        i += 1
        if abs(value) < 1e-6 and len(tiny) < 3:
            tiny.append(name)
        elif 1e-3 < abs(value) < 1e6 and len(ordinary) < 4:
            ordinary.append(name)
    names = ("bg", *ordinary, *tiny)
    regions = ((0, 0, 0, 0), *((4 + 14 * k, 4, 12, 18) for k in range(4)), *((4 + 10 * k, 28, 9, 16) for k in range(3)))
    labels = np.zeros((HEIGHT, WIDTH), np.int32)
    for index, (x0, y0, w, h) in enumerate(regions):
        if index:
            labels[y0 : y0 + h, x0 : x0 + w] = index
    coverage = np.stack([(labels == index) for index in range(len(names))]).astype(np.float32)
    for index, (x0, y0, w, h) in enumerate(regions):
        if not index:
            continue
        edge = x0 + w - 1
        following = index + 1 if index + 1 < len(names) else 1
        coverage[:, y0 : y0 + h, edge] = 0
        coverage[index, y0 : y0 + h, edge] = 0.5
        coverage[0, y0 : y0 + h, edge] = 0.3
        coverage[following, y0 : y0 + h, edge] = 0.2
    ids = [cryptomatte_id(name) for name in names]
    return CryptomatteTruth(
        names=names,
        hashes=tuple(h for h, _ in ids),
        ids=np.array([value for _, value in ids], np.float32),
        coverage=coverage,
        regions=regions,
    )


def _crypto_object_part() -> ExrPart:
    truth = crypto_object_truth()
    ranks = 2 * CRYPTO_LEVELS
    rank_id = np.zeros((ranks, HEIGHT, WIDTH), np.float32)
    rank_coverage = np.zeros((ranks, HEIGHT, WIDTH), np.float32)
    order = np.argsort(-truth.coverage, axis=0, kind="stable")
    for rank in range(min(ranks, len(truth.names))):
        coverage = np.take_along_axis(truth.coverage, order[rank][None], 0)[0]
        rank_id[rank] = np.where(coverage > 0, truth.ids[order[rank]], 0)
        rank_coverage[rank] = coverage
    channels, planes = list(RGBA), list(np.moveaxis(beauty_values(), -1, 0))
    channels += [f"{CRYPTO_TYPE_NAME}.{c}" for c in "RGB"]
    planes += list(np.moveaxis(pattern_values(3), -1, 0))  # the audit's preview was black
    for level in range(CRYPTO_LEVELS):
        layer = f"{CRYPTO_TYPE_NAME}{level:02d}"
        channels += [f"{layer}.{c}" for c in "RGBA"]
        planes += [rank_id[2 * level], rank_coverage[2 * level], rank_id[2 * level + 1], rank_coverage[2 * level + 1]]
    key = f"{murmurhash3_32(CRYPTO_TYPE_NAME.encode()):08x}"[:7]
    manifest = json.dumps({name: f"{h:08x}" for name, h in zip(truth.names, truth.hashes)})
    attributes = {
        f"cryptomatte/{key}/name": CRYPTO_TYPE_NAME,
        f"cryptomatte/{key}/hash": "MurmurHash3_32",
        f"cryptomatte/{key}/conversion": "uint32_to_float32",
        f"cryptomatte/{key}/manifest": manifest,
    }
    return ExrPart(np.stack(planes, -1), tuple(channels), "float", attributes=attributes)


def crypto_object_exr(directory) -> Path:
    """Float RGBA, a CryptoObject preview (``pattern_values(3)``) and 3 rank levels (6 ranks).

    The header holds the ``cryptomatte/*`` metadata, with an inline manifest.

    Level NN holds R = ID of rank 2*NN, G = its coverage, B = ID of rank
    2*NN + 1, A = its coverage. ``crypto_object_truth()`` gives the objects.
    """
    return write_exr(Path(directory) / "crypto_object.exr", _crypto_object_part())


# ---------------------------------------------------------------- sequences


@dataclass(frozen=True)
class ExrSequence:
    """A written sequence: ``pattern`` as LoadExrSequence takes it, and each frame number's file on disk."""

    pattern: str
    frames: dict[int, Path]


def _sequence(directory, name: str, prefix: str, frames: dict[int, ExrPart]) -> ExrSequence:
    folder = Path(directory) / name
    folder.mkdir(parents=True, exist_ok=True)
    paths = {frame: write_exr(folder / f"{prefix}.{frame:04d}.exr", part) for frame, part in frames.items()}
    return ExrSequence(str(folder / f"{prefix}.####.exr"), paths)


def _shot_frame(frame: int, width: int = WIDTH, height: int = HEIGHT, with_spec: bool = True) -> ExrPart:
    """Channel k of a layer holds base + 0.25 * k + ramp, as float32.

    base is 10 + frame for R, G, B, 1 for A, 100 + frame for diffuse and,
    unless left out, 200 + frame for spec. ramp = 0.25 * (y * width + x) /
    (width * height) is 0 at pixel (0, 0) and below 0.25, so values never
    overlap between channels or frames, and R[0, 0] = 10 + frame as in the audit.
    """
    yy, xx = np.mgrid[0:height, 0:width]
    ramp = 0.25 * (yy * width + xx) / (width * height)
    layers = [(10.0 + frame, ("R", "G", "B")), (1.0, ("A",)), (100.0 + frame, ("diffuse.R", "diffuse.G", "diffuse.B"))]
    if with_spec:
        layers.append((200.0 + frame, ("spec.R", "spec.G", "spec.B")))
    channels = tuple(name for _, names in layers for name in names)
    planes = [base + 0.25 * k + ramp for base, names in layers for k in range(len(names))]
    return ExrPart(np.stack(planes, -1).astype(np.float32), channels, "float")


SEQ_TRUNCATED_SIZE = 400


def seq_exrs(directory) -> ExrSequence:
    """``seq/shot.####.exr``, frames 1-5 and 7 (``_shot_frame``).

    Frame 2 has no ``spec`` layer; frame 3 is written whole and then cut to
    its first 400 bytes, inside the header; frame 4 is 32x24 (display window
    too); frame 6 does not exist.
    """
    frames = {
        frame: _shot_frame(frame, with_spec=frame != 2) if frame != 4 else _shot_frame(4, 32, 24)
        for frame in (1, 2, 3, 4, 5, 7)
    }
    sequence = _sequence(directory, "seq", "shot", frames)
    with open(sequence.frames[3], "r+b") as handle:
        handle.truncate(SEQ_TRUNCATED_SIZE)
    return sequence


def seq_sameres_exrs(directory) -> ExrSequence:
    """``seq_sameres/shot.####.exr``, frames 1-5, all 64x48; frame 2 has no ``spec`` layer."""
    return _sequence(directory, "seq_sameres", "shot", {f: _shot_frame(f, with_spec=f != 2) for f in range(1, 6)})


CRYPTO_SEQ_SHIFT = 5


def crypto_seq_exrs(directory) -> ExrSequence:
    """``crypto_seq/crypto.####.exr``: frame 1 is ``crypto_object``; frame 2 is it shifted right by
    5 pixels, wrapping around (OIIO's ``circular_shift``), cryptomatte and RGBA alike."""
    first = _crypto_object_part()
    shifted = np.roll(first.pixels, CRYPTO_SEQ_SHIFT, axis=1)
    second = ExrPart(shifted, first.channels, "float", attributes=first.attributes)
    return _sequence(directory, "crypto_seq", "crypto", {1: first, 2: second})


# ---------------------------------------------------------------- deep


def deep_exr(directory) -> Path:
    """A deep scanline file, 8x4 float RGBAZ, 2 samples per pixel: RGBA (0.5, 0.25, 0.1, 0.5), Z 1 and 2."""
    oiio = import_reference("OpenImageIO")
    path = Path(directory) / "deep_rgbaz.exr"
    spec = oiio.ImageSpec(8, 4, 5, oiio.FLOAT)
    spec.channelnames = (*RGBA, "Z")
    spec.deep = True
    spec.attribute("compression", "zips")
    buf = oiio.ImageBuf(spec)
    for y in range(4):
        for x in range(8):
            buf.set_deep_samples(x, y, 0, 2)
            for sample in range(2):
                for channel, value in enumerate((0.5, 0.25, 0.1, 0.5, 1.0 + sample)):
                    buf.set_deep_value(x, y, 0, channel, sample, value)
    if not buf.write(str(path)):
        raise RuntimeError(buf.geterror())
    return path


# File name -> generator, for every single-file layout above.
EXR_FIXTURES: dict[str, Callable[..., Path]] = {
    "multipart.exr": multipart_exr,
    "multipart_nobeautyfirst.exr": multipart_nobeautyfirst_exr,
    "layers_dotted.exr": layers_dotted_exr,
    "dw_offset.exr": dw_offset_exr,
    "dw_overscan.exr": dw_overscan_exr,
    "mixed_types.exr": mixed_types_exr,
    "uint32_only.exr": uint32_only_exr,
    "crypto_object.exr": crypto_object_exr,
}

# Directory name -> generator, for the sequences.
EXR_SEQUENCES: dict[str, Callable[..., ExrSequence]] = {
    "seq": seq_exrs,
    "seq_sameres": seq_sameres_exrs,
    "crypto_seq": crypto_seq_exrs,
}
