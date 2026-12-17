#!/usr/bin/env python3
"""Decode and encode Locoland VID files using separate color and height PNGs.

Usage:
    python vid_roundtrip.py --mode decode --vid source.vid --prefix output/name
    python vid_roundtrip.py --mode encode --vid destination.vid --prefix output/name

The prefix has no extension. The tool reads or writes:
    <prefix>_color.png
    <prefix>_height.png (only when the VID has height data)
    <prefix>.ini

Requirements:
    python -m pip install Pillow

Supported VID types:
    - RLE SpriteVid resources, including indexed palettes and RGB565 sprites
    - Terrain ground texture VIDs (imageFlags bit 0x20) with SURF and DATA chunks

INI files contain only reconstruction metadata. Source VID blobs, source palettes,
and redundant chunk headers are not embedded. Standard 256x256 terrain tile layouts
are regenerated from the image dimensions; non-standard tile tables are compressed.
"""

from __future__ import annotations

import argparse
import configparser
import json
import struct
import sys
import zlib
from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

try:
    from PIL import Image
except ImportError:
    print("Pillow is required. Install it with: python -m pip install Pillow", file=sys.stderr)
    raise SystemExit(2)


# VID imageFlags.
FLAG_HEIGHT = 0x004
FLAG_PALETTE = 0x008
FLAG_BGRA_PALETTE = 0x010
FLAG_GROUND_TILES = 0x020
FLAG_COLOR_BOXES = 0x080
FLAG_COMPRESSED = 0x100
FLAG_MULTI_PALETTE = 0x400

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
PNG_MAX_PIXELS = 250_000_000

# Reserve zero for missing height and map valid heights to [1/256, 1].
Z_NORM_MIN = 256
Z_NORM_MAX = 65535


class VidError(Exception):
    """Raised when a VID or its editing files are invalid or unsupported."""


@dataclass
class Chunk:
    tag: bytes
    flags: int
    extra: int
    records: list[bytes]


@dataclass
class DecodedFrame:
    image: Image.Image
    depth: Optional[list[int]]
    shadow: list[tuple[int, int, int]]


@dataclass
class FrameLayout:
    crop: tuple[int, int, int, int]
    atlas_x: int
    atlas_y: int
    width: int
    height: int


@dataclass
class RgbaPng:
    width: int
    height: int
    rows: list[bytearray]

    def pixel(self, x: int, y: int) -> tuple[int, int, int, int]:
        row = self.rows[y]
        offset = x * 4
        return row[offset], row[offset + 1], row[offset + 2], row[offset + 3]


@dataclass
class GrayPng:
    width: int
    height: int
    bit_depth: int
    rows: list[bytearray]

    def sample(self, x: int, y: int) -> int:
        row = self.rows[y]
        if self.bit_depth == 8:
            return row[x]
        offset = x * 2
        return (row[offset] << 8) | row[offset + 1]

    def normalized16(self, x: int, y: int, normalization_mode: str) -> int:
        value = self.sample(x, y)
        if self.bit_depth == 16:
            return value
        if value == 0:
            return 0
        if normalization_mode == "reserve_zero_1_256":
            return Z_NORM_MIN + ((value - 1) * (Z_NORM_MAX - Z_NORM_MIN) + 127) // 254
        return value * 257


@dataclass
class TerrainTexture:
    width: int
    height: int
    color_data: bytes
    depth_data: Optional[bytes]


# -----------------------------------------------------------------------------
# RES container handling
# -----------------------------------------------------------------------------


def _read_container(path: Path) -> tuple[bytes, list[Chunk]]:
    data = path.read_bytes()
    if len(data) < 12 or data[:4] != b"RES " or data[8:12] != b"VID ":
        raise VidError("Expected a RES container with type 'VID '.")

    declared_size = struct.unpack_from("<I", data, 4)[0]
    chunks: list[Chunk] = []
    offset = 12
    unpadded_size = 4

    while offset < len(data):
        if offset + 20 > len(data):
            raise VidError(f"Truncated chunk header at offset 0x{offset:X}.")

        tag = data[offset:offset + 4]
        chunk_size, flags = struct.unpack_from("<II", data, offset + 4)
        chunk_end = offset + 8 + chunk_size
        if chunk_end > len(data):
            raise VidError(f"Chunk {tag!r} extends beyond the end of the file.")
        if not (flags & 0x80000000):
            raise VidError(f"Chunk {tag!r} uses an unsupported legacy header.")

        extra, record_count = struct.unpack_from("<II", data, offset + 12)
        if record_count > 100_000:
            raise VidError(f"Implausible record count in chunk {tag!r}.")

        records: list[bytes] = []
        record_offset = offset + 20
        for _ in range(record_count):
            if record_offset + 4 > chunk_end:
                raise VidError(f"Truncated record size in chunk {tag!r}.")
            record_size = struct.unpack_from("<I", data, record_offset)[0]
            record_offset += 4
            if record_offset + record_size > chunk_end:
                raise VidError(f"Record in chunk {tag!r} extends beyond the chunk.")
            records.append(data[record_offset:record_offset + record_size])
            record_offset += record_size

        if record_offset != chunk_end:
            raise VidError(f"Records do not fill chunk {tag!r} exactly.")

        chunks.append(Chunk(tag, flags, extra, records))
        unpadded_size += 8 + chunk_size
        offset = chunk_end
        if chunk_size & 1 and offset < len(data):
            if data[offset:offset + 1] != b"\0":
                raise VidError(f"Missing alignment byte after chunk {tag!r}.")
            offset += 1

    if declared_size != unpadded_size:
        raise VidError(
            f"Container size field is inconsistent (declared {declared_size}, "
            f"calculated {unpadded_size})."
        )
    if offset != len(data):
        raise VidError("Unexpected trailing bytes after the last VID chunk.")

    return data[:4], chunks


def _write_container(signature: bytes, chunks: list[Chunk]) -> bytes:
    if signature != b"RES ":
        raise VidError("Only RES containers can be written by this version.")

    body = bytearray()
    unpadded_size = 4
    for index, chunk in enumerate(chunks):
        if len(chunk.tag) != 4:
            raise VidError("Invalid chunk tag in INI metadata.")
        if not (chunk.flags & 0x80000000):
            raise VidError("Invalid chunk flags in INI metadata.")

        payload = bytearray(struct.pack("<III", chunk.flags, chunk.extra, len(chunk.records)))
        for record in chunk.records:
            payload += struct.pack("<I", len(record))
            payload += record

        body += chunk.tag
        body += struct.pack("<I", len(payload))
        body += payload
        unpadded_size += 8 + len(payload)
        if len(payload) & 1 and index < len(chunks) - 1:
            body += b"\0"

    return b"RES " + struct.pack("<I", unpadded_size) + b"VID " + bytes(body)


def _chunk_map(chunks: list[Chunk]) -> dict[bytes, Chunk]:
    result: dict[bytes, Chunk] = {}
    for chunk in chunks:
        if chunk.tag in result:
            raise VidError(f"Duplicate chunk {chunk.tag!r} is not supported.")
        result[chunk.tag] = chunk
    return result


# -----------------------------------------------------------------------------
# PNG reading and writing
# -----------------------------------------------------------------------------


def _png_chunk(tag: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(tag)
    crc = zlib.crc32(payload, crc) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)


def _write_png(path: Path, width: int, height: int, bit_depth: int,
               color_type: int, rows: Iterable[bytes]) -> None:
    channels = {0: 1, 6: 4}.get(color_type)
    if channels is None or bit_depth not in (8, 16):
        raise VidError("Internal PNG writer received an unsupported PNG format.")
    bytes_per_sample = bit_depth // 8
    row_size = width * channels * bytes_per_sample
    if width <= 0 or height <= 0 or width * height > PNG_MAX_PIXELS:
        raise VidError(f"Invalid PNG dimensions: {width}x{height}.")

    ihdr = struct.pack(">IIBBBBB", width, height, bit_depth, color_type, 0, 0, 0)
    compressor = zlib.compressobj(level=6)
    compressed_parts: list[bytes] = []
    row_count = 0
    for row in rows:
        if len(row) != row_size:
            raise VidError("Internal PNG row has an unexpected size.")
        compressed = compressor.compress(b"\0" + row)
        if compressed:
            compressed_parts.append(compressed)
        row_count += 1
    compressed_parts.append(compressor.flush())
    if row_count != height:
        raise VidError("Internal PNG row count does not match its height.")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        PNG_SIGNATURE
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", b"".join(compressed_parts))
        + _png_chunk(b"IEND", b"")
    )


def _write_rgba8_png(path: Path, image: Image.Image) -> None:
    rgba = image.convert("RGBA")
    width, height = rgba.size
    raw = rgba.tobytes()
    rows = (raw[y * width * 4:(y + 1) * width * 4] for y in range(height))
    _write_png(path, width, height, 8, 6, rows)


def _write_gray16_png(path: Path, width: int, height: int,
                      values: Iterable[int]) -> None:
    iterator = iter(values)

    def rows() -> Iterable[bytes]:
        for _ in range(height):
            row = bytearray(width * 2)
            for x in range(width):
                try:
                    value = next(iterator)
                except StopIteration as exc:
                    raise VidError("Not enough grayscale samples for the PNG.") from exc
                struct.pack_into(">H", row, x * 2, max(0, min(65535, int(value))))
            yield bytes(row)
        try:
            next(iterator)
        except StopIteration:
            return
        raise VidError("Too many grayscale samples for the PNG.")

    _write_png(path, width, height, 16, 0, rows())


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def _read_png_rows(path: Path, expected_color_type: int | tuple[int, ...],
                   allowed_depths: tuple[int, ...]) -> tuple[int, int, int, int, list[bytearray]]:
    data = path.read_bytes()
    if not data.startswith(PNG_SIGNATURE):
        raise VidError(f"Not a PNG file: {path}")

    offset = len(PNG_SIGNATURE)
    width = height = bit_depth = color_type = interlace = None
    idat_parts: list[bytes] = []
    seen_end = False

    while offset + 12 <= len(data):
        size = struct.unpack_from(">I", data, offset)[0]
        tag = data[offset + 4:offset + 8]
        start = offset + 8
        end = start + size
        if end + 4 > len(data):
            raise VidError("Truncated PNG chunk.")
        payload = data[start:end]
        crc_stored = struct.unpack_from(">I", data, end)[0]
        crc_actual = zlib.crc32(tag)
        crc_actual = zlib.crc32(payload, crc_actual) & 0xFFFFFFFF
        if crc_actual != crc_stored:
            raise VidError(f"PNG chunk {tag!r} has an invalid CRC.")

        if tag == b"IHDR":
            if size != 13:
                raise VidError("Invalid PNG IHDR chunk.")
            width, height, bit_depth, color_type, compression, filtering, interlace = struct.unpack(">IIBBBBB", payload)
            if compression != 0 or filtering != 0:
                raise VidError("Unsupported PNG compression or filter method.")
        elif tag == b"IDAT":
            idat_parts.append(payload)
        elif tag == b"IEND":
            seen_end = True
            break
        offset = end + 4

    if not seen_end or width is None or height is None:
        raise VidError("PNG is missing IHDR or IEND.")
    expected_types = (expected_color_type,) if isinstance(expected_color_type, int) else expected_color_type
    if color_type not in expected_types or bit_depth not in allowed_depths:
        if 2 in expected_types or 6 in expected_types:
            raise VidError("The color image must be an 8-bit RGB or RGBA PNG.")
        raise VidError("The height image must be an 8-bit or 16-bit grayscale PNG.")
    if interlace != 0:
        raise VidError("Interlaced PNG files are not supported.")
    if width <= 0 or height <= 0 or width * height > PNG_MAX_PIXELS:
        raise VidError("PNG dimensions exceed the safety limit.")

    channels = {0: 1, 2: 3, 6: 4}.get(color_type)
    if channels is None:
        raise VidError(f"Unsupported PNG color type: {color_type}.")
    bytes_per_sample = bit_depth // 8
    bpp = channels * bytes_per_sample
    row_size = width * bpp
    try:
        raw = zlib.decompress(b"".join(idat_parts))
    except zlib.error as exc:
        raise VidError(f"Cannot decompress PNG image data: {exc}") from exc
    if len(raw) != height * (row_size + 1):
        raise VidError("PNG decompressed data has an unexpected size.")

    rows: list[bytearray] = []
    previous = bytearray(row_size)
    raw_offset = 0
    for _ in range(height):
        filter_type = raw[raw_offset]
        raw_offset += 1
        current = bytearray(raw[raw_offset:raw_offset + row_size])
        raw_offset += row_size
        if filter_type not in (0, 1, 2, 3, 4):
            raise VidError(f"Unsupported PNG filter type: {filter_type}.")

        for index in range(row_size):
            left = current[index - bpp] if index >= bpp else 0
            up = previous[index]
            upper_left = previous[index - bpp] if index >= bpp else 0
            if filter_type == 1:
                current[index] = (current[index] + left) & 0xFF
            elif filter_type == 2:
                current[index] = (current[index] + up) & 0xFF
            elif filter_type == 3:
                current[index] = (current[index] + ((left + up) >> 1)) & 0xFF
            elif filter_type == 4:
                current[index] = (current[index] + _paeth(left, up, upper_left)) & 0xFF

        rows.append(current)
        previous = current

    return width, height, bit_depth, color_type, rows


def _read_rgba8_png(path: Path) -> RgbaPng:
    width, height, _depth, color_type, rows = _read_png_rows(path, (2, 6), (8,))
    if color_type == 2:
        expanded_rows: list[bytearray] = []
        for row in rows:
            rgba = bytearray(width * 4)
            for x in range(width):
                source_offset = x * 3
                target_offset = x * 4
                rgba[target_offset:target_offset + 3] = row[source_offset:source_offset + 3]
                rgba[target_offset + 3] = 255
            expanded_rows.append(rgba)
        rows = expanded_rows
    return RgbaPng(width, height, rows)


def _read_gray_png(path: Path) -> GrayPng:
    width, height, bit_depth, _color_type, rows = _read_png_rows(path, 0, (8, 16))
    return GrayPng(width, height, bit_depth, rows)


# -----------------------------------------------------------------------------
# SpriteVid decoding
# -----------------------------------------------------------------------------


def _expand5(value: int) -> int:
    return (value << 3) | (value >> 2)


def _expand6(value: int) -> int:
    return (value << 2) | (value >> 4)


def _load_palette(raw: bytes, flags: int) -> list[tuple[int, int, int, int]]:
    if len(raw) == 768:
        if flags & FLAG_BGRA_PALETTE:
            raise VidError("BGRA palette flag is set, but the palette has no alpha bytes.")
        return [(*raw[index:index + 3], 255) for index in range(0, 768, 3)]

    if len(raw) == 1024 and flags & FLAG_BGRA_PALETTE:
        return [
            (raw[index + 2], raw[index + 1], raw[index], raw[index + 3])
            for index in range(0, 1024, 4)
        ]

    raise VidError(f"Unsupported palette size/format: {len(raw)} bytes.")


def _decode_frame_record(
    record: bytes,
    width: int,
    height: int,
    flags: int,
    palette: Optional[list[tuple[int, int, int, int]]],
) -> tuple[Optional[DecodedFrame], Optional[int]]:
    if len(record) == 6 and struct.unpack_from("<I", record, 0)[0] == 2:
        reference = struct.unpack_from("<h", record, 4)[0]
        return None, reference
    if len(record) < 8:
        raise VidError("Frame record is too short.")

    stored_size, shadow_count = struct.unpack_from("<Ih", record, 0)
    if stored_size != len(record) - 4:
        raise VidError("Frame record size field is inconsistent.")
    if shadow_count < 0 or shadow_count > 10_000:
        raise VidError(f"Invalid shadow-point count: {shadow_count}.")

    offset = 6
    shadow: list[tuple[int, int, int]] = []
    for _ in range(shadow_count):
        if offset + 6 > len(record):
            raise VidError("Truncated shadow-point list.")
        shadow.append(struct.unpack_from("<3h", record, offset))
        offset += 6

    if offset + 4 > len(record):
        raise VidError("Missing frame crop header.")
    top, line_count = struct.unpack_from("<hh", record, offset)
    offset += 4
    if top < 0 or line_count < 0 or top + line_count > height:
        raise VidError(f"Invalid RLE vertical bounds: top={top}, lines={line_count}.")

    has_depth = bool(flags & FLAG_HEIGHT)
    if has_depth and palette is None:
        raise VidError("Sprite height data without a palette is not supported.")

    rgba = bytearray(width * height * 4)
    depth_values = [0] * (width * height) if has_depth else None

    for row in range(line_count):
        x = 0
        runs_guard = 0
        while True:
            if offset + 2 > len(record):
                raise VidError("Truncated RLE row (missing terminator).")
            skip, count = record[offset], record[offset + 1]
            offset += 2
            if skip == 0 and count == 0:
                break

            x += skip
            if count == 0:
                runs_guard += 1
                if runs_guard > 100_000:
                    raise VidError("Too many zero-length RLE runs.")
                continue
            if x + count > width:
                raise VidError("RLE run exceeds the frame width.")

            row_y = top + row
            base_pixel = row_y * width + x

            if has_depth:
                depth_size = count * 2
                if offset + depth_size > len(record):
                    raise VidError("Truncated height plane in frame record.")
                for index in range(count):
                    depth_values[base_pixel + index] = struct.unpack_from("<H", record, offset + index * 2)[0]
                offset += depth_size

            if palette is not None:
                if offset + count > len(record):
                    raise VidError("Truncated palette-index run.")
                indexes = record[offset:offset + count]
                offset += count
                for index, palette_index in enumerate(indexes):
                    pixel_offset = (base_pixel + index) * 4
                    rgba[pixel_offset:pixel_offset + 4] = bytes(palette[palette_index])
            else:
                byte_count = count * 2
                if offset + byte_count > len(record):
                    raise VidError("Truncated RGB565 run.")
                for index in range(count):
                    value = struct.unpack_from("<H", record, offset + index * 2)[0]
                    red = _expand5((value >> 11) & 0x1F)
                    green = _expand6((value >> 5) & 0x3F)
                    blue = _expand5(value & 0x1F)
                    pixel_offset = (base_pixel + index) * 4
                    rgba[pixel_offset:pixel_offset + 4] = bytes((red, green, blue, 255))
                offset += byte_count

            x += count
            runs_guard += 1
            if runs_guard > width + 1024:
                raise VidError("RLE row has too many runs.")

    if offset != len(record):
        raise VidError("Unexpected trailing bytes in frame record.")

    image = Image.frombytes("RGBA", (width, height), bytes(rgba))
    return DecodedFrame(image, depth_values, shadow), None


def _frame_record_extent(record: bytes, flags: int) -> Optional[tuple[int, int]]:
    if len(record) == 6 and struct.unpack_from("<I", record, 0)[0] == 2:
        return None
    if len(record) < 8:
        raise VidError("Frame record is too short.")

    stored_size, shadow_count = struct.unpack_from("<Ih", record, 0)
    if stored_size != len(record) - 4:
        raise VidError("Frame record size field is inconsistent.")
    if shadow_count < 0 or shadow_count > 10_000:
        raise VidError(f"Invalid shadow-point count: {shadow_count}.")

    offset = 6 + shadow_count * 6
    if offset + 4 > len(record):
        raise VidError("Missing frame crop header.")
    top, line_count = struct.unpack_from("<hh", record, offset)
    offset += 4
    if top < 0 or line_count < 0:
        raise VidError(f"Invalid RLE vertical bounds: top={top}, lines={line_count}.")

    bytes_per_pixel = (1 if flags & FLAG_PALETTE else 2) + (2 if flags & FLAG_HEIGHT else 0)
    max_x = 0
    for _ in range(line_count):
        x = 0
        runs_guard = 0
        while True:
            if offset + 2 > len(record):
                raise VidError("Truncated RLE row (missing terminator).")
            skip, count = record[offset], record[offset + 1]
            offset += 2
            if skip == 0 and count == 0:
                break
            x += skip
            if count:
                x += count
                max_x = max(max_x, x)
                pixel_bytes = count * bytes_per_pixel
                if offset + pixel_bytes > len(record):
                    raise VidError("Truncated pixel data in frame record.")
                offset += pixel_bytes
            runs_guard += 1
            if runs_guard > 100_000:
                raise VidError("RLE row has too many runs.")
            if x > PNG_MAX_PIXELS:
                raise VidError("RLE frame width exceeds the safety limit.")

    if offset != len(record):
        raise VidError("Unexpected trailing bytes in frame record.")
    max_y = top + line_count
    if max_y > PNG_MAX_PIXELS:
        raise VidError("RLE frame height exceeds the safety limit.")
    return max_x, max_y


def _decode_sprite(path: Path) -> tuple[dict, list[DecodedFrame]]:
    _signature, chunks = _read_container(path)
    chunk_map = _chunk_map(chunks)
    chunk_order = [chunk.tag for chunk in chunks]

    if b"HEAD" not in chunk_map or b"DATA" not in chunk_map:
        raise VidError("SpriteVid must contain HEAD and DATA chunks.")
    if chunk_order not in ([b"HEAD", b"PAL ", b"DATA"], [b"HEAD", b"DATA"]):
        raise VidError("Unsupported SpriteVid chunk layout. Expected HEAD, [PAL ], DATA.")

    head_chunk = chunk_map[b"HEAD"]
    if len(head_chunk.records) != 1 or len(head_chunk.records[0]) != 10:
        raise VidError("HEAD must contain exactly one 10-byte record.")
    flags, frame_speed_ms, header_frame_count, width, height = struct.unpack("<HHhhh", head_chunk.records[0])

    if flags & FLAG_GROUND_TILES:
        raise VidError("Terrain VID was routed to the SpriteVid decoder.")
    if flags & FLAG_COLOR_BOXES:
        raise VidError("ColorVid resources are not supported by this editor.")
    if flags & FLAG_COMPRESSED:
        raise VidError("Arithmetic-compressed VID records (imageFlags 0x100) are not supported.")
    if flags & FLAG_MULTI_PALETTE:
        raise VidError("Multi-army palette VIDs (imageFlags 0x400) are not supported.")

    palette = None
    palette_raw = b""
    if flags & FLAG_PALETTE:
        if b"PAL " not in chunk_map or len(chunk_map[b"PAL "].records) != 1:
            raise VidError("Palette flag is set, but there is no single PAL record.")
        palette_raw = chunk_map[b"PAL "].records[0]
        palette = _load_palette(palette_raw, flags)
    elif b"PAL " in chunk_map:
        raise VidError("PAL chunk exists, but the palette flag is not set.")

    if flags & FLAG_HEIGHT and palette is None:
        raise VidError("Sprite height data without a palette is not supported.")

    data_records = chunk_map[b"DATA"].records
    if not data_records:
        raise VidError("DATA chunk contains no frames.")
    if len(data_records) > 32767:
        raise VidError("Too many frames for the signed 16-bit VID header.")

    extents = [_frame_record_extent(record, flags) for record in data_records]
    canvas_width = max([max(width, 1)] + [extent[0] for extent in extents if extent is not None])
    canvas_height = max([max(height, 1)] + [extent[1] for extent in extents if extent is not None])
    if canvas_width * canvas_height > PNG_MAX_PIXELS:
        raise VidError(f"Decoded frame canvas is too large: {canvas_width}x{canvas_height}.")

    frames: list[DecodedFrame] = []
    for index, record in enumerate(data_records):
        decoded, reference = _decode_frame_record(record, canvas_width, canvas_height, flags, palette)
        if reference is not None:
            if reference < 0 or reference >= index:
                raise VidError(f"Frame {index} references invalid earlier frame {reference}.")
            source = frames[reference]
            frames.append(DecodedFrame(
                source.image.copy(),
                list(source.depth) if source.depth is not None else None,
                list(source.shadow),
            ))
        else:
            frames.append(decoded)

    metadata = {
        "flags": flags,
        "frame_speed_ms": frame_speed_ms,
        "frame_count": len(frames),
        "width": width,
        "height": height,
        "canvas_width": canvas_width,
        "canvas_height": canvas_height,
        "has_z": bool(flags & FLAG_HEIGHT),
    }
    return metadata, frames


def _grid_columns_for_frame_count(frame_count: int) -> int:
    """Choose a horizontal grid width for large, evenly divisible frame sets."""
    if frame_count <= 16:
        return 1

    # Keep 24 frames in a compact 4-row by 6-column layout.
    if frame_count == 24:
        return 6

    # Prefer wider rows for large animation sets.
    if frame_count % 32 == 0:
        return 32
    if frame_count % 16 == 0:
        return 16
    if frame_count % 8 == 0:
        return 8
    return 1


def _make_layout(
    frames: list[DecodedFrame], crop_padding: int = 1,
) -> tuple[list[FrameLayout], int, int, int, str, int, int, int]:
    """Pack alpha-bounded frames with a crop margin clipped to the source canvas."""
    if crop_padding < 0:
        raise VidError("Crop padding must be zero or a positive integer.")

    expanded_boxes: list[Optional[tuple[int, int, int, int]]] = []
    for frame in frames:
        box = frame.image.getchannel("A").getbbox()
        if box is None:
            expanded_boxes.append(None)
            continue
        left, top, right, bottom = box
        expanded_boxes.append((
            max(0, left - crop_padding),
            max(0, top - crop_padding),
            min(frame.image.width, right + crop_padding),
            min(frame.image.height, bottom + crop_padding),
        ))

    nonempty = [box for box in expanded_boxes if box is not None]
    grid_columns = _grid_columns_for_frame_count(len(frames))
    use_grid = grid_columns > 1
    columns = grid_columns if use_grid else 1

    if not nonempty:
        rows = (len(frames) // columns) if use_grid else 1
        layouts = [FrameLayout((0, 0, 0, 0), 0, 0, 0, 0) for _ in frames]
        return layouts, 1, 1, 0, "grid" if use_grid else "row", columns, rows, crop_padding

    origin_y = min(box[1] for box in nonempty)
    bottom_y = max(box[3] for box in nonempty)
    content_height = max(1, bottom_y - origin_y)
    max_crop_width = max(box[2] - box[0] for box in nonempty)
    layouts: list[FrameLayout] = []

    if use_grid:
        rows = (len(frames) + columns - 1) // columns
        cell_width = max(1, max_crop_width)
        cell_height = max(1, content_height)
        sheet_width = columns * cell_width
        sheet_height = rows * cell_height

        for index, box in enumerate(expanded_boxes):
            column = index % columns
            row = index // columns
            cell_x = column * cell_width
            cell_y = row * cell_height
            if box is None:
                layouts.append(FrameLayout((0, 0, 0, 0), cell_x, cell_y, 0, 0))
                continue
            left, top, right, bottom = box
            crop_width = right - left
            crop_height = bottom - top
            atlas_x = cell_x
            atlas_y = cell_y + (top - origin_y)
            layouts.append(FrameLayout(box, atlas_x, atlas_y, crop_width, crop_height))
    else:
        rows = 1
        sheet_height = content_height
        cursor_x = 0
        for box in expanded_boxes:
            if box is None:
                layouts.append(FrameLayout((0, 0, 0, 0), cursor_x, 0, 0, 0))
                continue
            left, top, right, bottom = box
            crop_width = right - left
            crop_height = bottom - top
            atlas_x = cursor_x
            atlas_y = top - origin_y
            layouts.append(FrameLayout(box, atlas_x, atlas_y, crop_width, crop_height))
            cursor_x += crop_width
        sheet_width = max(1, cursor_x)

    if sheet_width * sheet_height > PNG_MAX_PIXELS:
        raise VidError(f"Sprite atlas is too large: {sheet_width}x{sheet_height}.")

    return (layouts, max(1, sheet_width), max(1, sheet_height), origin_y,
            "grid" if use_grid else "row", columns, rows, crop_padding)


def _normalize_z_value(raw_z: int, z_min: int, z_max: int) -> int:
    """Map nonzero source height to 256..65535, reserving zero for missing data."""
    if raw_z == 0:
        return 0
    if z_max <= z_min:
        return Z_NORM_MIN
    source_span = z_max - z_min
    source_offset = max(0, min(source_span, raw_z - z_min))
    target_span = Z_NORM_MAX - Z_NORM_MIN
    return Z_NORM_MIN + (source_offset * target_span + source_span // 2) // source_span


def _restore_z_value(normalized: int, z_min: int, z_max: int,
                     normalization_mode: str) -> int:
    """Restore source height from a normalized grayscale sample."""
    if normalization_mode == "legacy_0_1":
        if z_max <= z_min:
            return z_min
        return z_min + (normalized * (z_max - z_min) + 32767) // 65535

    if normalization_mode != "reserve_zero_1_256":
        raise VidError(f"Unsupported height normalization mode: {normalization_mode!r}.")
    if normalized == 0:
        return 0
    if z_max <= z_min:
        return z_min

    code = max(Z_NORM_MIN, min(Z_NORM_MAX, normalized))
    source_span = z_max - z_min
    target_span = Z_NORM_MAX - Z_NORM_MIN
    return z_min + ((code - Z_NORM_MIN) * source_span + target_span // 2) // target_span


def _sprite_color_image(frames: list[DecodedFrame], layout: list[FrameLayout],
                        sheet_width: int, sheet_height: int) -> Image.Image:
    image = Image.new("RGBA", (sheet_width, sheet_height), (0, 0, 0, 0))
    for frame, item in zip(frames, layout):
        if item.width and item.height:
            image.paste(frame.image.crop(item.crop), (item.atlas_x, item.atlas_y))
    return image


def _sprite_height_values(frames: list[DecodedFrame], layout: list[FrameLayout],
                          sheet_width: int, sheet_height: int,
                          has_z: bool, z_min: int, z_max: int) -> Iterable[int]:
    for y in range(sheet_height):
        row = [0] * sheet_width
        if has_z:
            for frame, item in zip(frames, layout):
                local_y = y - item.atlas_y
                if not item.width or local_y < 0 or local_y >= item.height:
                    continue
                source_y = item.crop[1] + local_y
                if frame.depth is None:
                    raise VidError("A frame is missing its expected height plane.")
                for local_x in range(item.width):
                    source_x = item.crop[0] + local_x
                    if frame.image.getpixel((source_x, source_y))[3] == 0:
                        continue
                    raw_z = frame.depth[source_y * frame.image.width + source_x]
                    row[item.atlas_x + local_x] = _normalize_z_value(raw_z, z_min, z_max)
        yield from row


# -----------------------------------------------------------------------------
# Terrain VID decoding
# -----------------------------------------------------------------------------


def _read_terrain_textures(surf: bytes, flags: int) -> list[TerrainTexture]:
    if len(surf) < 2:
        raise VidError("SURF record is too short.")
    stored_count = struct.unpack_from("<h", surf, 0)[0]
    if stored_count < 0:
        raise VidError("SURF contains a negative texture count.")
    step = 2 if flags & FLAG_HEIGHT else 1
    if stored_count % step:
        raise VidError("SURF texture count is inconsistent with the height flag.")

    offset = 2
    textures: list[TerrainTexture] = []
    for index in range(stored_count // step):
        if offset + 8 > len(surf):
            raise VidError(f"SURF texture {index}: truncated texture header.")
        width, height, color_size = struct.unpack_from("<hhI", surf, offset)
        offset += 8
        if width <= 0 or height <= 0 or width * height > PNG_MAX_PIXELS:
            raise VidError(f"SURF texture {index}: invalid dimensions {width}x{height}.")
        if color_size != width * height * 2 or offset + color_size > len(surf):
            raise VidError(f"SURF texture {index}: invalid RGB16 color data size.")
        color_data = surf[offset:offset + color_size]
        offset += color_size

        depth_data = None
        if flags & FLAG_HEIGHT:
            if offset + 4 > len(surf):
                raise VidError(f"SURF texture {index}: missing height data size.")
            depth_size = struct.unpack_from("<I", surf, offset)[0]
            offset += 4
            if depth_size != width * height * 2 or offset + depth_size > len(surf):
                raise VidError(f"SURF texture {index}: invalid 16-bit height data size.")
            depth_data = surf[offset:offset + depth_size]
            offset += depth_size

        textures.append(TerrainTexture(width, height, color_data, depth_data))

    if offset != len(surf):
        raise VidError("SURF record contains unexpected trailing bytes.")
    return textures


def _terrain_tile_struct(flags: int) -> struct.Struct:
    return struct.Struct("<9i" if flags & 0x10 else "<i8h")


def _parse_terrain_tiles(data: bytes, flags: int) -> list[tuple[int, ...]]:
    tile_struct = _terrain_tile_struct(flags)
    if len(data) % tile_struct.size:
        raise VidError("Terrain DATA record has an invalid tile-table size.")
    if len(data) // tile_struct.size > 100_000:
        raise VidError("Terrain has an implausibly large number of tiles.")
    return [tile_struct.unpack_from(data, offset) for offset in range(0, len(data), tile_struct.size)]


def _regular_terrain_tile_table(width: int, height: int, flags: int) -> bytes:
    """Rebuild the standard column-major 256-pixel ground tile table."""
    if width <= 0 or height <= 0:
        raise VidError("Terrain dimensions must be positive.")

    columns = (width + 255) // 256
    rows = (height + 255) // 256
    count = columns * rows
    if count > 100_000:
        raise VidError("Terrain has an implausibly large number of tiles.")

    record = _terrain_tile_struct(flags)
    use_height_pairs = bool(flags & FLAG_HEIGHT)
    output = bytearray()
    for index in range(count):
        x = (index // rows) * 256
        y = (index % rows) * 256
        tile_width = min(256, width - x)
        tile_height = min(256, height - y)
        texture = index * (2 if use_height_pairs else 1)
        next_index = (index + 1) % count
        values = (0, texture, 0, 0, tile_width, tile_height, x, y, next_index)
        try:
            output += record.pack(*values)
        except struct.error as exc:
            raise VidError(f"Regular terrain tile table exceeds its field limits: {exc}") from exc
    return bytes(output)


def _terrain_textures_from_tiles(
    tiles: list[tuple[int, ...]], flags: int
) -> list[TerrainTexture]:
    """Derive texture dimensions from the tile table; no duplicate size table is needed."""
    count = len(tiles)
    order = [tile[1] // 2 if flags & FLAG_HEIGHT else tile[1] for tile in tiles]
    if sorted(order) != list(range(count)):
        raise VidError("Terrain tile table does not reference each texture exactly once.")

    textures: list[Optional[TerrainTexture]] = [None] * count
    for texture_index, tile in zip(order, tiles):
        tile_width, tile_height = tile[4], tile[5]
        if tile_width <= 0 or tile_height <= 0:
            raise VidError(f"Terrain tile {texture_index} has invalid dimensions.")
        textures[texture_index] = TerrainTexture(tile_width, tile_height, b"", None)
    if any(texture is None for texture in textures):
        raise VidError("Terrain tile table has missing texture dimensions.")
    return [texture for texture in textures if texture is not None]


def _compact_frame_layout(layout: list[FrameLayout]) -> str:
    """Serialize only the six values needed to put each cropped frame back."""
    records = []
    for item in layout:
        left, top, _right, _bottom = item.crop
        records.append(",".join(str(value) for value in (
            left, top, item.width, item.height, item.atlas_x, item.atlas_y
        )))
    return "|".join(records)


def _parse_compact_frame_layout(text: str, expected_count: int) -> list[tuple[int, int, int, int, int, int]]:
    records = []
    if text.strip():
        for index, record in enumerate(text.split("|")):
            try:
                values = tuple(int(value) for value in record.split(","))
            except ValueError as exc:
                raise VidError(f"Invalid compact frame layout entry {index}: {exc}") from exc
            if len(values) != 6:
                raise VidError(f"Compact frame layout entry {index} must have six integers.")
            records.append(values)
    if len(records) != expected_count:
        raise VidError(
            f"Compact frame layout has {len(records)} entries; expected {expected_count}."
        )
    return records


def _compact_shadow_points(frames: list[DecodedFrame]) -> str:
    """Store only non-empty shadow lists, grouped by frame index."""
    entries = []
    for index, frame in enumerate(frames):
        if frame.shadow:
            points = ";".join(",".join(str(value) for value in point) for point in frame.shadow)
            entries.append(f"{index}:{points}")
    return "|".join(entries)


def _parse_compact_shadow_points(text: str, frame_count: int) -> list[list[tuple[int, int, int]]]:
    result: list[list[tuple[int, int, int]]] = [[] for _ in range(frame_count)]
    if not text.strip():
        return result
    for entry in text.split("|"):
        try:
            frame_text, points_text = entry.split(":", 1)
            frame_index = int(frame_text)
        except ValueError as exc:
            raise VidError(f"Invalid compact shadow-points entry {entry!r}.") from exc
        if not 0 <= frame_index < frame_count or result[frame_index]:
            raise VidError(f"Invalid or duplicate shadow-points frame index {frame_index}.")
        result[frame_index] = _parse_shadow_points(points_text, frame_index)
    return result


def _terrain_layout(width: int, height: int, flags: int,
                    textures: list[TerrainTexture],
                    tiles: list[tuple[int, ...]]) -> dict[int, tuple[int, int, int, int, tuple[int, ...]]]:
    """Validate a complete ground layout and map texture indices to destination boxes."""
    if not textures or len(tiles) != len(textures):
        raise VidError("Terrain ground must have exactly one tile-table entry per texture.")
    if len(textures) > 32767:
        raise VidError("Terrain has too many textures for the SURF texture count.")

    has_z = bool(flags & FLAG_HEIGHT)
    order = [tile[1] // 2 if has_z else tile[1] for tile in tiles]
    if sorted(order) != list(range(len(textures))):
        raise VidError("Terrain tile table does not reference each SURF texture exactly once.")

    layout: dict[int, tuple[int, int, int, int, tuple[int, ...]]] = {}
    boxes: list[tuple[int, int, int, int]] = []
    covered_area = 0
    for texture_index, tile in zip(order, tiles):
        texture = textures[texture_index]
        offset_x, offset_y, tile_width, tile_height, x, y = tile[2:8]
        if offset_x != 0 or offset_y != 0:
            raise VidError("Terrain tiles with nonzero source offsets are not supported.")
        if tile_width != texture.width or tile_height != texture.height:
            raise VidError(
                f"Terrain tile {texture_index} dimensions do not match its SURF texture."
            )
        if x < 0 or y < 0 or x + tile_width > width or y + tile_height > height:
            raise VidError(f"Terrain tile {texture_index} lies outside the HEAD image bounds.")

        box = (x, y, x + tile_width, y + tile_height)
        for previous in boxes:
            if not (box[2] <= previous[0] or box[0] >= previous[2]
                    or box[3] <= previous[1] or box[1] >= previous[3]):
                raise VidError("Terrain tiles overlap; this is not a simple ground layout.")
        boxes.append(box)
        covered_area += tile_width * tile_height
        layout[texture_index] = (x, y, tile_width, tile_height, tile)

    if covered_area != width * height:
        raise VidError(
            "Terrain tiles do not cover the complete HEAD image. Only complete ground layouts are supported."
        )
    return layout


def _decode_rgb16_texture(texture: TerrainTexture, flags: int) -> Image.Image:
    pixels = bytearray(texture.width * texture.height * 4)
    argb4444 = (flags & 0x3) == 0x3
    for index in range(texture.width * texture.height):
        value = struct.unpack_from("<H", texture.color_data, index * 2)[0]
        offset = index * 4
        if argb4444:
            alpha = ((value >> 12) & 0x0F) * 17
            red = ((value >> 8) & 0x0F) * 17
            green = ((value >> 4) & 0x0F) * 17
            blue = (value & 0x0F) * 17
        else:
            red = _expand5((value >> 11) & 0x1F)
            green = _expand6((value >> 5) & 0x3F)
            blue = _expand5(value & 0x1F)
            alpha = 255
        pixels[offset:offset + 4] = bytes((red, green, blue, alpha))
    return Image.frombytes("RGBA", (texture.width, texture.height), bytes(pixels))


def _decode_terrain(path: Path) -> tuple[dict, Image.Image, array]:
    _signature, chunks = _read_container(path)
    chunk_map = _chunk_map(chunks)
    order = [chunk.tag for chunk in chunks]
    if order != [b"HEAD", b"SURF", b"DATA"]:
        raise VidError("Terrain VID must contain HEAD, SURF and DATA chunks in that order.")
    if any(tag not in chunk_map for tag in (b"HEAD", b"SURF", b"DATA")):
        raise VidError("Terrain VID is missing HEAD, SURF or DATA.")

    head_records = chunk_map[b"HEAD"].records
    if len(head_records) != 1 or len(head_records[0]) != 10:
        raise VidError("Terrain HEAD must contain exactly one 10-byte record.")
    flags, frame_speed_ms, frame_count, width, height = struct.unpack("<HHhhh", head_records[0])
    if not flags & FLAG_GROUND_TILES:
        raise VidError("VID does not have the terrain texture flag (0x20).")
    if flags & (FLAG_PALETTE | FLAG_COLOR_BOXES | FLAG_COMPRESSED | FLAG_MULTI_PALETTE):
        raise VidError("This terrain VID uses unsupported palette, color-box or compressed flags.")
    if frame_count != 1:
        raise VidError("Terrain ground VID must have exactly one frame in HEAD.")
    if width <= 0 or height <= 0 or width * height > PNG_MAX_PIXELS:
        raise VidError(f"Invalid terrain image dimensions: {width}x{height}.")
    if len(chunk_map[b"SURF"].records) != 1 or len(chunk_map[b"DATA"].records) != 1:
        raise VidError("Terrain SURF and DATA chunks must each contain one record.")

    textures = _read_terrain_textures(chunk_map[b"SURF"].records[0], flags)
    tiles = _parse_terrain_tiles(chunk_map[b"DATA"].records[0], flags)
    layout = _terrain_layout(width, height, flags, textures, tiles)

    color_image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    raw_height = array("H", [0]) * (width * height)

    for texture_index, texture in enumerate(textures):
        x, y, tile_width, tile_height, _tile = layout[texture_index]
        texture_image = _decode_rgb16_texture(texture, flags)
        color_image.paste(texture_image, (x, y))

        if texture.depth_data is not None:
            tile_values = array("H")
            tile_values.frombytes(texture.depth_data)
            if sys.byteorder != "little":
                tile_values.byteswap()
            for row in range(tile_height):
                src_start = row * tile_width
                dst_start = (y + row) * width + x
                raw_height[dst_start:dst_start + tile_width] = tile_values[src_start:src_start + tile_width]

    height_values = [value for value in raw_height if value > 0] if flags & FLAG_HEIGHT else []
    z_min = min(height_values) if height_values else 0
    z_max = max(height_values) if height_values else 0

    tile_data = chunk_map[b"DATA"].records[0]
    regular_tile_data = _regular_terrain_tile_table(width, height, flags)
    if tile_data == regular_tile_data:
        tile_mode, stored_tile_data = "grid256", b""
    else:
        compressed_tiles = zlib.compress(tile_data, 9)
        if len(compressed_tiles) < len(tile_data):
            tile_mode, stored_tile_data = "zlib_hex", compressed_tiles
        else:
            tile_mode, stored_tile_data = "raw_hex", tile_data

    metadata = {
        "vid_type": "terrain",
        "flags": flags,
        "width": width,
        "height": height,
        "has_z": bool(flags & FLAG_HEIGHT),
        "terrain_tile_mode": tile_mode,
        # Preserve only non-standard tile layouts; standard 256x256 grids are derived.
        "terrain_tile_data": stored_tile_data,
        "terrain_tile_count": len(tiles),
    }
    return metadata, color_image, raw_height


# -----------------------------------------------------------------------------
# INI metadata and common decode output
# -----------------------------------------------------------------------------


def _save_ini(prefix: Path, metadata: dict, z_min: int, z_max: int,
              frames: Optional[list[DecodedFrame]] = None,
              layout: Optional[list[FrameLayout]] = None,
              sheet_width: Optional[int] = None, sheet_height: Optional[int] = None,
              crop_padding: Optional[int] = None) -> Path:
    """Write minimal editable metadata; image data, palettes and source VID are not embedded."""
    config = configparser.ConfigParser(interpolation=None)
    vid_type = metadata["vid_type"]
    flags = metadata["flags"]

    values = {
        "format_version": "3",
        "vid_type": vid_type,
        "image_flags": f"0x{flags:04X}",
        "width": str(metadata["width"]),
        "height": str(metadata["height"]),
    }
    if metadata["has_z"]:
        values.update({"z_min": str(z_min), "z_max": str(z_max)})

    if vid_type == "sprite":
        if not frames or not layout or sheet_width is None or sheet_height is None:
            raise VidError("Sprite metadata is missing its frame layout.")
        values.update({
            "canvas_width": str(metadata["canvas_width"]),
            "canvas_height": str(metadata["canvas_height"]),
            "sheet_width": str(sheet_width),
            "sheet_height": str(sheet_height),
            "frame_layout": _compact_frame_layout(layout),
        })
        if crop_padding is not None:
            values["crop_padding"] = str(crop_padding)
        if len(frames) > 1:
            values["frame_count"] = str(len(frames))
            values["frame_speed_ms"] = str(metadata["frame_speed_ms"])
        shadows = _compact_shadow_points(frames)
        if shadows:
            values["shadow_points"] = shadows
    elif vid_type == "terrain":
        values["terrain_tile_mode"] = metadata["terrain_tile_mode"]
        if metadata["terrain_tile_mode"] in ("zlib_hex", "raw_hex"):
            values["terrain_tile_data"] = metadata["terrain_tile_data"].hex()
    else:
        raise VidError(f"Cannot save metadata for unknown VID type {vid_type!r}.")

    config["VID"] = values
    ini_path = Path(str(prefix) + ".ini")
    ini_path.parent.mkdir(parents=True, exist_ok=True)
    with ini_path.open("w", encoding="utf-8", newline="\n") as stream:
        config.write(stream, space_around_delimiters=False)
    return ini_path


def _decode_mode(vid_path: Path, prefix: Path, crop_padding: int = 1) -> int:
    if crop_padding < 0:
        raise VidError("Crop padding must be zero or a positive integer.")

    _signature, chunks = _read_container(vid_path)
    chunk_map = _chunk_map(chunks)
    if b"HEAD" not in chunk_map or len(chunk_map[b"HEAD"].records) != 1:
        raise VidError("VID must contain one HEAD record.")
    if len(chunk_map[b"HEAD"].records[0]) != 10:
        raise VidError("VID HEAD record must be 10 bytes.")
    flags = struct.unpack_from("<H", chunk_map[b"HEAD"].records[0])[0]

    prefix.parent.mkdir(parents=True, exist_ok=True)
    color_path = Path(str(prefix) + "_color.png")
    height_path = Path(str(prefix) + "_height.png")
    if flags & FLAG_GROUND_TILES:
        metadata, color_image, raw_height = _decode_terrain(vid_path)
        _write_rgba8_png(color_path, color_image)
        z_values = [value for value in raw_height if value > 0] if metadata["has_z"] else []
        z_min = min(z_values) if z_values else 0
        z_max = max(z_values) if z_values else 0
        if metadata["has_z"]:
            values = (
                _normalize_z_value(value, z_min, z_max) if value > 0 else 0
                for value in raw_height
            )
            _write_gray16_png(height_path, metadata["width"], metadata["height"], values)
        elif height_path.exists():
            height_path.unlink()
        ini_path = _save_ini(prefix, metadata, z_min, z_max)
        print(f"Decoded terrain VID: {vid_path}")
        print(f"Terrain size: {metadata['width']}x{metadata['height']}, tiles: {metadata['terrain_tile_count']}")
        print(f"Height: {'yes' if metadata['has_z'] else 'no'}, source range: {z_min}..{z_max}")
    else:
        metadata, frames = _decode_sprite(vid_path)
        (layout, sheet_width, sheet_height, origin_y, layout_mode,
         grid_columns, grid_rows, used_crop_padding) = _make_layout(frames, crop_padding)
        depth_values: list[int] = []
        if metadata["has_z"]:
            for frame in frames:
                if frame.depth is None:
                    continue
                alpha = frame.image.getchannel("A").tobytes()
                depth_values.extend(
                    raw_z for raw_z, alpha_value in zip(frame.depth, alpha)
                    if alpha_value > 0 and raw_z > 0
                )
        z_min = min(depth_values) if depth_values else 0
        z_max = max(depth_values) if depth_values else 0
        color_image = _sprite_color_image(frames, layout, sheet_width, sheet_height)
        _write_rgba8_png(color_path, color_image)
        if metadata["has_z"]:
            _write_gray16_png(
                height_path, sheet_width, sheet_height,
                _sprite_height_values(frames, layout, sheet_width, sheet_height,
                                      metadata["has_z"], z_min, z_max),
            )
        elif height_path.exists():
            height_path.unlink()
        metadata["vid_type"] = "sprite"
        ini_path = _save_ini(prefix, metadata, z_min, z_max,
                             frames, layout, sheet_width, sheet_height,
                             used_crop_padding)
        speed = metadata["frame_speed_ms"]
        fps = (1000.0 / speed) if speed else 0.0
        print(f"Decoded SpriteVid: {vid_path}")
        print(
            f"Frames: {len(frames)}, HEAD size: {metadata['width']}x{metadata['height']}, "
            f"frame canvas: {metadata['canvas_width']}x{metadata['canvas_height']}, "
            f"sheet: {sheet_width}x{sheet_height}, layout: {layout_mode} "
            f"({grid_columns}x{grid_rows}), FPS: {fps:.4f}, crop padding: {used_crop_padding}"
        )
        print(f"Height: {'yes' if metadata['has_z'] else 'no'}, source range: {z_min}..{z_max}")

    print(f"Color PNG (RGBA 8-bit): {color_path}")
    if metadata["has_z"]:
        print(f"Height PNG (grayscale 16-bit): {height_path}")
    else:
        print("Height PNG: not created (VID has no height data).")
    print(f"INI: {ini_path}")
    return 0


# -----------------------------------------------------------------------------
# SpriteVid encoding
# -----------------------------------------------------------------------------


def _parse_shadow_points(text: str, frame_index: int) -> list[tuple[int, int, int]]:
    if not text.strip():
        return []
    points = []
    for item in text.split(";"):
        values = item.split(",")
        if len(values) != 3:
            raise VidError(f"Frame {frame_index}: malformed shadow point {item!r}.")
        try:
            point = tuple(int(value.strip()) for value in values)
        except ValueError as exc:
            raise VidError(f"Frame {frame_index}: invalid shadow point {item!r}.") from exc
        if any(value < -32768 or value > 32767 for value in point):
            raise VidError(f"Frame {frame_index}: shadow point is outside the signed 16-bit range.")
        points.append(point)
    if len(points) > 32767:
        raise VidError(f"Frame {frame_index}: too many shadow points.")
    return points


def _build_palette_from_png(
    png: RgbaPng,
    use_bgra: bool,
) -> tuple[list[tuple[int, int, int, int]], bytes, bool]:
    """Build a fresh 256-color palette from visible RGBA pixels in the edited PNG."""
    max_samples = 1_000_000
    visible_count = 0
    has_partial_alpha = False

    for row in png.rows:
        for offset in range(0, len(row), 4):
            alpha = row[offset + 3]
            if alpha == 0:
                continue
            visible_count += 1
            if alpha < 255:
                has_partial_alpha = True

    use_bgra = use_bgra or has_partial_alpha
    if visible_count == 0:
        palette = [(0, 0, 0, 255)] * 256
    else:
        sample_stride = max(1, (visible_count + max_samples - 1) // max_samples)
        samples = bytearray()
        visible_index = 0
        for row in png.rows:
            for offset in range(0, len(row), 4):
                alpha = row[offset + 3]
                if alpha == 0:
                    continue
                if visible_index % sample_stride == 0:
                    samples.extend(row[offset:offset + 4])
                visible_index += 1

        sample_count = len(samples) // 4
        sample_image = Image.frombytes("RGBA", (sample_count, 1), bytes(samples))
        quantized = sample_image.quantize(
            colors=256,
            method=Image.Quantize.FASTOCTREE,
            dither=Image.Dither.NONE,
        )
        palette_bytes = quantized.getpalette("RGBA")
        if palette_bytes is None or len(palette_bytes) < 256 * 4:
            raise VidError("Pillow did not produce a complete 256-entry RGBA palette.")
        palette = [
            tuple(palette_bytes[index:index + 4])
            for index in range(0, 256 * 4, 4)
        ]

    if use_bgra:
        palette_raw = bytes(
            channel
            for red, green, blue, alpha in palette
            for channel in (blue, green, red, alpha)
        )
    else:
        palette_raw = bytes(
            channel
            for red, green, blue, _alpha in palette
            for channel in (red, green, blue)
        )
        palette = [(red, green, blue, 255) for red, green, blue, _alpha in palette]

    return palette, palette_raw, use_bgra


def _palette_indexer(palette: list[tuple[int, int, int, int]]):
    exact: dict[tuple[int, int, int, int], int] = {}
    for index, color in enumerate(palette):
        exact.setdefault(color, index)
    cache: dict[tuple[int, int, int, int], int] = {}

    def find(color: tuple[int, int, int, int]) -> int:
        if color in exact:
            return exact[color]
        if color in cache:
            return cache[color]
        best_index = 0
        best_distance = None
        for index, candidate in enumerate(palette):
            distance = (
                (color[0] - candidate[0]) ** 2
                + (color[1] - candidate[1]) ** 2
                + (color[2] - candidate[2]) ** 2
                + (color[3] - candidate[3]) ** 2
            )
            if best_distance is None or distance < best_distance:
                best_distance = distance
                best_index = index
        cache[color] = best_index
        return best_index

    return find


def _encode_frame(
    rgba: bytearray,
    depth: Optional[list[int]],
    width: int,
    height: int,
    has_z: bool,
    palette: Optional[list[tuple[int, int, int, int]]],
    get_palette_index,
    shadow: list[tuple[int, int, int]],
) -> bytes:
    alpha = rgba[3::4]
    indexed_pixels = None
    local_palette_map = None

    if palette is not None:
        if get_palette_index is None:
            raise VidError("A palette index mapper is missing.")
        frame_image = Image.frombytes("RGBA", (width, height), bytes(rgba))
        local_quantized = frame_image.quantize(
            colors=256,
            method=Image.Quantize.FASTOCTREE,
            dither=Image.Dither.NONE,
        )
        local_palette_bytes = local_quantized.getpalette("RGBA")
        if local_palette_bytes is None or len(local_palette_bytes) < 256 * 4:
            raise VidError("Pillow did not produce a complete frame palette.")
        local_palette_map = [
            get_palette_index(tuple(local_palette_bytes[index:index + 4]))
            for index in range(0, 256 * 4, 4)
        ]
        indexed_pixels = local_quantized.tobytes()

    drawn_rows = [y for y in range(height) if any(alpha[y * width:(y + 1) * width])]
    if drawn_rows:
        top = drawn_rows[0]
        line_count = drawn_rows[-1] - top + 1
    else:
        top = 0
        line_count = 0

    body = bytearray(struct.pack("<h", len(shadow)))
    for point in shadow:
        body += struct.pack("<3h", *point)
    body += struct.pack("<hh", top, line_count)

    for y in range(top, top + line_count):
        row_start = y * width
        x = 0
        row_cursor = 0
        while x < width:
            while x < width and alpha[row_start + x] == 0:
                x += 1
            if x >= width:
                break

            run_start = x
            while x < width and alpha[row_start + x] > 0:
                x += 1
            run_end = x
            skip = run_start - row_cursor
            while skip > 255:
                body += b"\xff\x00"
                skip -= 255

            first_chunk = True
            position = run_start
            while position < run_end:
                count = min(255, run_end - position)
                body += bytes((skip if first_chunk else 0, count))

                if has_z:
                    if depth is None:
                        raise VidError("Missing height data while encoding a frame.")
                    for pixel_x in range(position, position + count):
                        body += struct.pack("<H", depth[row_start + pixel_x])

                if palette is not None:
                    for pixel_x in range(position, position + count):
                        local_index = indexed_pixels[row_start + pixel_x]
                        body.append(local_palette_map[local_index])
                else:
                    for pixel_x in range(position, position + count):
                        pixel_offset = (row_start + pixel_x) * 4
                        red, green, blue = rgba[pixel_offset:pixel_offset + 3]
                        value = ((red >> 3) << 11) | ((green >> 2) << 5) | (blue >> 3)
                        body += struct.pack("<H", value)

                first_chunk = False
                position += count
                skip = 0

            row_cursor = run_end
        body += b"\0\0"

    return struct.pack("<I", len(body)) + body


def _read_ini(path: Path) -> configparser.ConfigParser:
    config = configparser.ConfigParser(interpolation=None)
    try:
        with path.open("r", encoding="utf-8") as stream:
            config.read_file(stream)
    except (OSError, configparser.Error) as exc:
        raise VidError(f"Cannot read INI metadata {path}: {exc}") from exc
    if "VID" not in config:
        raise VidError("INI file does not contain a [VID] section.")
    if config["VID"].getint("format_version", fallback=0) not in (2, 3):
        raise VidError("Unsupported INI format version. Decode the VID again with this script version.")
    return config


def _scale_coord(value: int, new_size: int, old_size: int) -> int:
    """Scale a non-negative coordinate using integer round-half-up arithmetic."""
    if old_size <= 0:
        raise VidError("Original PNG sheet dimensions in INI must be positive.")
    if value < 0:
        raise VidError("Cannot scale a negative image coordinate.")
    return (value * new_size + old_size // 2) // old_size


def _scale_signed(value: int, new_size: int, old_size: int) -> int:
    """Scale a signed coordinate while keeping symmetric round-half-up behavior."""
    if old_size <= 0:
        raise VidError("Original PNG sheet dimensions in INI must be positive.")
    numerator = value * new_size
    if numerator >= 0:
        return (numerator + old_size // 2) // old_size
    return -((-numerator + old_size // 2) // old_size)


def _height_sample_to_source(gray: GrayPng, x: int, y: int,
                             z_min: int, z_max: int,
                             normalization_mode: str) -> int:
    normalized = gray.normalized16(x, y, normalization_mode)
    return max(0, min(65535, _restore_z_value(normalized, z_min, z_max, normalization_mode)))


def _encode_sprite_mode(vid_path: Path, prefix: Path,
                        config: configparser.ConfigParser,
                        color_png: RgbaPng, height_png: Optional[GrayPng]) -> int:
    meta = config["VID"]
    version = meta.getint("format_version", fallback=2)
    try:
        flags = int(meta["image_flags"], 0)
        frame_count = meta.getint("frame_count", fallback=1)
        width = meta.getint("width")
        height = meta.getint("height")
        canvas_width = meta.getint("canvas_width")
        canvas_height = meta.getint("canvas_height")
        has_z = bool(flags & FLAG_HEIGHT)
        z_min = meta.getint("z_min", fallback=0)
        z_max = meta.getint("z_max", fallback=0)
        z_normalization = "reserve_zero_1_256"
        sheet_width = meta.getint("sheet_width")
        sheet_height = meta.getint("sheet_height")
    except (KeyError, ValueError, configparser.Error) as exc:
        raise VidError(f"Invalid [VID] metadata: {exc}") from exc

    # A single-frame VID has no animation timing. Use the same conventional default
    # as OpenLocoland's generated ground resources when writing its HEAD record.
    frame_speed_ms = meta.getint("frame_speed_ms", fallback=71)
    signature = b"RES "

    if canvas_width <= 0 or canvas_height <= 0 or frame_count <= 0:
        raise VidError("Invalid frame canvas dimensions or frame count in INI.")
    if sheet_width <= 0 or sheet_height <= 0:
        raise VidError("Original image dimensions in INI must be positive.")
    if has_z and height_png is not None and (
            color_png.width != height_png.width or color_png.height != height_png.height):
        raise VidError("_color.png and _height.png must have exactly the same dimensions.")
    if canvas_width * canvas_height > PNG_MAX_PIXELS:
        raise VidError("Frame canvas in INI exceeds the safety limit.")
    if z_min < 0 or z_max > 65535 or z_min > z_max:
        raise VidError("Invalid source height range in INI.")
    if has_z and not flags & FLAG_PALETTE:
        raise VidError("Sprite height output requires a paletted sprite VID.")

    expected_chunks = ["HEAD", "PAL ", "DATA"] if flags & FLAG_PALETTE else ["HEAD", "DATA"]
    if flags & (FLAG_GROUND_TILES | FLAG_COLOR_BOXES | FLAG_COMPRESSED | FLAG_MULTI_PALETTE):
        raise VidError("INI does not describe a supported SpriteVid.")

    if version >= 3:
        compact_layout = _parse_compact_frame_layout(meta.get("frame_layout", ""), frame_count)
        compact_shadows = _parse_compact_shadow_points(meta.get("shadow_points", ""), frame_count)
    else:
        compact_layout = None
        compact_shadows = None

    has_palette = bool(flags & FLAG_PALETTE)
    if has_palette:
        palette, palette_raw, use_bgra = _build_palette_from_png(
            color_png, bool(flags & FLAG_BGRA_PALETTE)
        )
        if use_bgra:
            flags |= FLAG_BGRA_PALETTE
        else:
            flags &= ~FLAG_BGRA_PALETTE
        get_palette_index = _palette_indexer(palette)
        print(f"Palette rebuilt from edited color PNG: 256 entries, {'BGRA' if use_bgra else 'RGB'} format.")
    else:
        palette = None
        palette_raw = b""
        get_palette_index = None

    scale_x = color_png.width / sheet_width
    scale_y = color_png.height / sheet_height
    new_canvas_width = max(1, _scale_coord(canvas_width, color_png.width, sheet_width))
    new_canvas_height = max(1, _scale_coord(canvas_height, color_png.height, sheet_height))
    new_head_width = _scale_signed(width, color_png.width, sheet_width) if width > 0 else width
    new_head_height = _scale_signed(height, color_png.height, sheet_height) if height > 0 else height

    max_signed_dimension = 32767
    if max(new_canvas_width, new_canvas_height, new_head_width, new_head_height) > max_signed_dimension:
        raise VidError("Resized VID dimensions exceed the signed 16-bit limit of 32767 pixels.")
    if new_canvas_width * new_canvas_height > PNG_MAX_PIXELS:
        raise VidError("Resized frame canvas exceeds the safety limit.")

    if has_z and height_png is not None and height_png.bit_depth == 8:
        print("WARNING: 8-bit height input reduces the available height precision to 254 nonzero levels.", file=sys.stderr)

    frame_records: list[bytes] = []
    for frame_index in range(frame_count):
        if version >= 3:
            left, top, crop_width, crop_height, atlas_x, atlas_y = compact_layout[frame_index]
            right, bottom = left + crop_width, top + crop_height
            shadow = compact_shadows[frame_index]
        else:
            section_name = f"Frame_{frame_index:05d}"
            if section_name not in config:
                raise VidError(f"Missing [{section_name}] section in INI.")
            section = config[section_name]
            try:
                crop = tuple(int(value.strip()) for value in section["crop"].split(","))
                if len(crop) != 4:
                    raise ValueError("crop needs four numbers")
                left, top, right, bottom = crop
                atlas_x = section.getint("atlas_x")
                atlas_y = section.getint("atlas_y")
                crop_width = section.getint("crop_width")
                crop_height = section.getint("crop_height")
                shadow = _parse_shadow_points(section.get("shadow_points", ""), frame_index)
            except (KeyError, ValueError, configparser.Error) as exc:
                raise VidError(f"Invalid [{section_name}] metadata: {exc}") from exc

        if min(left, top, right, bottom, atlas_x, atlas_y, crop_width, crop_height) < 0:
            raise VidError(f"Frame {frame_index} contains negative crop or atlas coordinates.")
        if right - left != crop_width or bottom - top != crop_height:
            raise VidError(f"Frame {frame_index} crop box and crop dimensions disagree.")
        if right > canvas_width or bottom > canvas_height:
            raise VidError(f"Frame {frame_index} crop extends outside the original frame canvas.")
        if atlas_x + crop_width > sheet_width or atlas_y + crop_height > sheet_height:
            raise VidError(f"Frame {frame_index} crop extends outside the original PNG sheet.")

        source_left = _scale_coord(atlas_x, color_png.width, sheet_width)
        source_right = _scale_coord(atlas_x + crop_width, color_png.width, sheet_width)
        source_top = _scale_coord(atlas_y, color_png.height, sheet_height)
        source_bottom = _scale_coord(atlas_y + crop_height, color_png.height, sheet_height)
        resized_crop_width = source_right - source_left
        resized_crop_height = source_bottom - source_top

        target_left = _scale_coord(left, color_png.width, sheet_width)
        target_top = _scale_coord(top, color_png.height, sheet_height)
        if target_left + resized_crop_width > new_canvas_width or target_top + resized_crop_height > new_canvas_height:
            raise VidError(
                f"Frame {frame_index} scaled crop falls outside the resized frame canvas. "
                "The color/height PNGs may have been cropped or their layout changed."
            )

        rgba = bytearray(new_canvas_width * new_canvas_height * 4)
        depth_values = [0] * (new_canvas_width * new_canvas_height) if has_z else None
        for crop_y in range(resized_crop_height):
            source_y = source_top + crop_y
            target_y = target_top + crop_y
            for crop_x in range(resized_crop_width):
                source_x = source_left + crop_x
                target_x = target_left + crop_x
                red, green, blue, alpha = color_png.pixel(source_x, source_y)
                target_offset = (target_y * new_canvas_width + target_x) * 4
                rgba[target_offset:target_offset + 4] = bytes((red, green, blue, alpha))

                if has_z and height_png is not None and alpha > 0:
                    raw_z = _height_sample_to_source(
                        height_png, source_x, source_y, z_min, z_max, z_normalization
                    )
                    depth_values[target_y * new_canvas_width + target_x] = raw_z

        scaled_shadow = [
            (
                _scale_signed(point[0], color_png.width, sheet_width),
                _scale_signed(point[1], color_png.height, sheet_height),
                point[2],
            )
            for point in shadow
        ]
        if any(value < -32768 or value > 32767 for point in scaled_shadow for value in point):
            raise VidError(f"Frame {frame_index} scaled shadow points exceed the signed 16-bit range.")

        frame_records.append(_encode_frame(
            rgba, depth_values, new_canvas_width, new_canvas_height, has_z,
            palette, get_palette_index, scaled_shadow,
        ))

    chunks: list[Chunk] = []
    for tag_name in expected_chunks:
        tag = tag_name.encode("latin-1")
        if tag == b"HEAD":
            records = [struct.pack("<HHhhh", flags, frame_speed_ms, frame_count,
                                   new_head_width, new_head_height)]
        elif tag == b"PAL ":
            records = [palette_raw]
        elif tag == b"DATA":
            records = frame_records
        else:
            raise VidError(f"Unsupported chunk in SpriteVid: {tag_name!r}.")
        chunks.append(Chunk(tag, 0x80000000, 0, records))

    output_data = _write_container(signature, chunks)
    vid_path.parent.mkdir(parents=True, exist_ok=True)
    vid_path.write_bytes(output_data)

    fps = 1000.0 / frame_speed_ms if frame_speed_ms else 0.0
    print(f"Encoded SpriteVid: {vid_path}")
    print(f"Frames: {frame_count}, size: {new_head_width}x{new_head_height}, FPS: {fps:.4f}")
    print(
        f"Color/height scale: X={scale_x:.6f}, Y={scale_y:.6f}; "
        f"sheet {sheet_width}x{sheet_height} -> {color_png.width}x{color_png.height}"
    )
    print(f"Height: {'yes' if has_z else 'no'}")
    return 0


# -----------------------------------------------------------------------------
# Terrain VID encoding
# -----------------------------------------------------------------------------


def _encode_rgb565(image: Image.Image) -> bytes:
    rgba = image.convert("RGBA").tobytes()
    result = bytearray((len(rgba) // 4) * 2)
    for index in range(len(rgba) // 4):
        red, green, blue = rgba[index * 4:index * 4 + 3]
        value = ((red >> 3) << 11) | ((green >> 2) << 5) | (blue >> 3)
        struct.pack_into("<H", result, index * 2, value)
    return bytes(result)


def _encode_argb4444(image: Image.Image) -> bytes:
    rgba = image.convert("RGBA").tobytes()
    result = bytearray((len(rgba) // 4) * 2)
    for index in range(len(rgba) // 4):
        red, green, blue, alpha = rgba[index * 4:index * 4 + 4]
        value = ((alpha >> 4) << 12) | ((red >> 4) << 8) | ((green >> 4) << 4) | (blue >> 4)
        struct.pack_into("<H", result, index * 2, value)
    return bytes(result)


def _encode_terrain_mode(vid_path: Path, config: configparser.ConfigParser,
                         color_image: Image.Image, height_image: Optional[GrayPng]) -> int:
    meta = config["VID"]
    version = meta.getint("format_version", fallback=2)
    try:
        flags = int(meta["image_flags"], 0)
        width = meta.getint("width")
        height = meta.getint("height")
        has_z = bool(flags & FLAG_HEIGHT)
        z_min = meta.getint("z_min", fallback=0)
        z_max = meta.getint("z_max", fallback=0)
        normalization_mode = "reserve_zero_1_256"
    except (KeyError, ValueError, TypeError, configparser.Error) as exc:
        raise VidError(f"Invalid terrain [VID] metadata: {exc}") from exc

    # Terrain resources are static. OpenLocoland's new-ground writer uses 71 ms
    # and one frame; no animation metadata is needed in the INI.
    frame_speed_ms = 71
    frame_count = 1
    if version == 2:
        frame_speed_ms = meta.getint("frame_speed_ms", fallback=71)
        texture_sizes = json.loads(meta["terrain_texture_sizes"])
        tile_data = bytes.fromhex(meta["terrain_tile_table_hex"])
    else:
        tile_mode = meta.get("terrain_tile_mode", "grid256").strip().lower()
        if tile_mode == "grid256":
            tile_data = _regular_terrain_tile_table(width, height, flags)
        elif tile_mode in ("zlib_hex", "raw_hex"):
            packed_hex = meta.get("terrain_tile_data", "")
            if not packed_hex:
                raise VidError("Terrain metadata is missing its non-standard tile table.")
            try:
                packed_data = bytes.fromhex(packed_hex)
                tile_data = zlib.decompress(packed_data) if tile_mode == "zlib_hex" else packed_data
            except (ValueError, zlib.error) as exc:
                raise VidError(f"Invalid stored terrain tile table: {exc}") from exc
        else:
            raise VidError(f"Unknown terrain tile layout mode: {tile_mode!r}.")
        texture_sizes = None

    if not flags & FLAG_GROUND_TILES:
        raise VidError("INI terrain type does not match imageFlags.")
    if flags & (FLAG_PALETTE | FLAG_COLOR_BOXES | FLAG_COMPRESSED | FLAG_MULTI_PALETTE):
        raise VidError("This terrain VID uses unsupported flags.")
    if width <= 0 or height <= 0 or width * height > PNG_MAX_PIXELS:
        raise VidError("Invalid terrain dimensions in INI.")
    if color_image.size != (width, height):
        raise VidError(
            f"Terrain color PNG must stay at the original size {width}x{height}; "
            "terrain tile dimensions and positions are stored in the VID tile table."
        )
    if has_z and height_image is not None and (height_image.width != width or height_image.height != height):
        raise VidError("Terrain _height.png must have the same dimensions as _color.png.")
    if z_min < 0 or z_max > 65535 or z_min > z_max:
        raise VidError("Invalid source terrain height range in INI.")

    tile_records = _parse_terrain_tiles(tile_data, flags)
    if texture_sizes is not None:
        # Compatibility with older v2 INI files.
        if not isinstance(texture_sizes, list) or len(texture_sizes) != len(tile_records):
            raise VidError("Terrain texture-size table does not match its tile count.")
        textures_meta = []
        for index, size in enumerate(texture_sizes):
            if not isinstance(size, list) or len(size) != 2:
                raise VidError(f"Invalid terrain texture size entry {index}.")
            texture_width, texture_height = int(size[0]), int(size[1])
            if texture_width <= 0 or texture_height <= 0:
                raise VidError(f"Invalid terrain texture dimensions at index {index}.")
            textures_meta.append(TerrainTexture(texture_width, texture_height, b"", None))
    else:
        textures_meta = _terrain_textures_from_tiles(tile_records, flags)

    layout = _terrain_layout(width, height, flags, textures_meta, tile_records)

    if has_z and height_image is not None and height_image.bit_depth == 8:
        print("WARNING: 8-bit height input reduces the available height precision to 254 nonzero levels.", file=sys.stderr)

    surf = bytearray(struct.pack("<h", len(textures_meta) * (2 if has_z else 1)))
    argb4444 = (flags & 0x3) == 0x3
    for texture_index, texture_meta in enumerate(textures_meta):
        x, y, tile_width, tile_height, _tile = layout[texture_index]
        box = (x, y, x + tile_width, y + tile_height)
        tile_color = color_image.crop(box)
        color_data = _encode_argb4444(tile_color) if argb4444 else _encode_rgb565(tile_color)
        surf += struct.pack("<hhI", tile_width, tile_height, len(color_data))
        surf += color_data

        if has_z:
            depth_data = bytearray(tile_width * tile_height * 2)
            for local_y in range(tile_height):
                for local_x in range(tile_width):
                    raw_z = 0
                    if height_image is not None:
                        raw_z = _height_sample_to_source(
                            height_image, x + local_x, y + local_y,
                            z_min, z_max, normalization_mode,
                        )
                    struct.pack_into("<H", depth_data,
                                     (local_y * tile_width + local_x) * 2, raw_z)
            surf += struct.pack("<I", len(depth_data))
            surf += depth_data

    chunks = [
        Chunk(b"HEAD", 0x80000000, 0, [
            struct.pack("<HHhhh", flags, frame_speed_ms, frame_count, width, height)
        ]),
        Chunk(b"SURF", 0x80000000, 0, [bytes(surf)]),
        Chunk(b"DATA", 0x80000000, 0, [tile_data]),
    ]
    output_data = _write_container(b"RES ", chunks)
    vid_path.parent.mkdir(parents=True, exist_ok=True)
    vid_path.write_bytes(output_data)

    print(f"Encoded terrain VID: {vid_path}")
    print(f"Terrain size: {width}x{height}, tiles: {len(textures_meta)}, format: {'A4R4G4B4' if argb4444 else 'R5G6B5'}")
    print(f"Height: {'yes' if has_z else 'no'}")
    return 0



# -----------------------------------------------------------------------------
# CLI and mode dispatch
# -----------------------------------------------------------------------------


def _encode_mode(vid_path: Path, prefix: Path) -> int:
    color_path = Path(str(prefix) + "_color.png")
    height_path = Path(str(prefix) + "_height.png")
    ini_path = Path(str(prefix) + ".ini")

    if not color_path.is_file():
        raise VidError(f"Color PNG file not found: {color_path}")
    if not ini_path.is_file():
        raise VidError(f"INI metadata file not found: {ini_path}")

    config = _read_ini(ini_path)
    vid_meta = config["VID"]
    vid_type = vid_meta.get("vid_type", "").strip().lower()
    if vid_type not in ("sprite", "terrain"):
        raise VidError(f"Unknown or missing vid_type in INI: {vid_type!r}.")
    try:
        has_z = bool(int(vid_meta["image_flags"], 0) & FLAG_HEIGHT)
    except (KeyError, ValueError) as exc:
        raise VidError(f"Invalid or missing image_flags in INI: {exc}") from exc

    color_png = _read_rgba8_png(color_path)
    if height_path.is_file():
        height_png: Optional[GrayPng] = _read_gray_png(height_path)
    else:
        height_png = None
        if has_z:
            warning = (
                "WARNING: Height PNG is missing; the VID has a height plane, "
                "so Encode will fill it with zero values."
            )
        else:
            warning = "WARNING: Height PNG is missing; this VID has no height plane, continuing without it."
        print(warning, file=sys.stderr)

    if has_z and height_png is not None and (
            color_png.width != height_png.width or color_png.height != height_png.height):
        raise VidError("_color.png and _height.png must have exactly the same dimensions.")
    if not has_z and height_png is not None:
        print("WARNING: Height PNG exists, but this VID has no height flag; the file will be ignored.", file=sys.stderr)

    color_image = Image.frombytes(
        "RGBA", (color_png.width, color_png.height),
        b"".join(bytes(row) for row in color_png.rows),
    )

    if vid_type == "sprite":
        return _encode_sprite_mode(vid_path, prefix, config, color_png, height_png)
    return _encode_terrain_mode(vid_path, config, color_image, height_png)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Decode/encode Locoland SpriteVid and terrain VID files using separate "
            "8-bit RGB/RGBA color and optional 8/16-bit grayscale height PNGs plus INI metadata."
        )
    )
    parser.add_argument(
        "--mode", "-m", required=True, choices=("decode", "encode"),
        help="Operation mode: decode or encode",
    )
    parser.add_argument(
        "--vid", "-v", required=True, type=Path,
        help="Source VID for decode; destination VID for encode",
    )
    parser.add_argument(
        "--prefix", "-p", required=True, type=Path,
        help="File path prefix without extension; produces/reads _color.png, optional _height.png and .ini",
    )
    parser.add_argument(
        "--crop-padding", type=int, default=1,
        help="Extra pixels around each non-transparent sprite crop (decode only; default: 1)",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    vid_path = args.vid.expanduser().resolve()
    prefix = args.prefix.expanduser().resolve()

    try:
        if args.crop_padding < 0:
            raise VidError("--crop-padding must be zero or a positive integer.")
        if args.mode == "decode":
            if not vid_path.is_file():
                raise VidError(f"VID file does not exist: {vid_path}")
            return _decode_mode(vid_path, prefix, args.crop_padding)
        return _encode_mode(vid_path, prefix)
    except (VidError, OSError, struct.error, ValueError, TypeError, IndexError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
