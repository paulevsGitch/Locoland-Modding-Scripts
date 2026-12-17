#!/usr/bin/env python3
"""Generate Locoland ColorVid (.vid) light assets from an INI file."""

from __future__ import annotations

import argparse
import configparser
import math
import re
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


CONTAINER_MAGIC = b"RES "
RESOURCE_TYPE = b"VID "
CHUNK_HEAD = b"HEAD"
CHUNK_DATA = b"DATA"
CHUNK_PALETTE = b"PAL "
CHUNK_FLAGS = 0x80000000
COLOR_VID_FLAGS = 0x00A0
HEAD_WIDTH = 2
HEAD_HEIGHT = 2
DEFAULT_FLICKER_PERIOD_MS = 568


@dataclass(frozen=True)
class Light:
    name: str
    light_type: str
    color_hex: str | None = None
    color_rgb: tuple[int, int, int] | None = None
    frame_speed_ms: int | None = None
    min_brightness: float | None = None
    max_brightness: float | None = None
    flicker_period_ms: int | None = None
    start_brightness: float | None = None
    end_brightness: float | None = None
    duration_ms: int | None = None
    extend_start: int = 0
    extend_end: int = 0
    source_vid: Path | None = None
    pixel_x: int | None = None
    pixel_y: int | None = None


@dataclass(frozen=True)
class SpriteVid:
    image_flags: int
    frame_speed_ms: int
    frame_count: int
    width: int
    height: int
    palette: tuple[tuple[int, int, int], ...] | None
    frame_records: tuple[bytes, ...]


def _parse_color(value: str, section: str) -> tuple[str, tuple[int, int, int]]:
    raw = value.strip()
    if raw.startswith("#"):
        raw = raw[1:]
    elif raw.lower().startswith("0x"):
        raw = raw[2:]
    if not re.fullmatch(r"[0-9a-fA-F]{6}", raw):
        raise ValueError(f"[{section}] color must be a 6-digit RRGGBB value")
    rgb = tuple(int(raw[i : i + 2], 16) for i in (0, 2, 4))
    if rgb == (0, 0, 0):
        raise ValueError(f"[{section}] black (#000000) is not visible as a ColorVid light")
    return f"#{raw.upper()}", rgb  # type: ignore[return-value]


def _get_float(section: configparser.SectionProxy, key: str) -> float:
    if key not in section:
        raise ValueError(f"[{section.name}] missing required key: {key}")
    try:
        value = float(section[key])
    except ValueError as exc:
        raise ValueError(f"[{section.name}] {key} must be a number") from exc
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"[{section.name}] {key} must be in [0, 1]")
    return value


def _get_int(
    section: configparser.SectionProxy, key: str, default: int | None = None
) -> int:
    if key not in section:
        if default is None:
            raise ValueError(f"[{section.name}] missing required key: {key}")
        return default
    raw = section[key].strip()
    try:
        return int(raw, 0 if raw.lower().startswith("0x") else 10)
    except ValueError as exc:
        raise ValueError(f"[{section.name}] {key} must be an integer") from exc


def _reject_keys(
    section: configparser.SectionProxy, keys: tuple[str, ...], light_type: str
) -> None:
    present = [key for key in keys if key in section]
    if present:
        joined = ", ".join(present)
        raise ValueError(
            f"[{section.name}] {joined} cannot be used with type = {light_type}"
        )


def _require_frame_speed(section: configparser.SectionProxy) -> int:
    frame_speed_ms = _get_int(section, "frame_speed_ms")
    if not 1 <= frame_speed_ms <= 65535:
        raise ValueError(f"[{section.name}] frame_speed_ms must be between 1 and 65535")
    return frame_speed_ms


def load_config(path: Path) -> list[Light]:
    parser = configparser.ConfigParser(
        interpolation=None, inline_comment_prefixes=(";",)
    )
    parser.optionxform = str.lower
    try:
        with path.open("r", encoding="utf-8-sig") as stream:
            parser.read_file(stream)
    except OSError as exc:
        raise ValueError(f"cannot read INI file {path}: {exc}") from exc

    lights: list[Light] = []
    for section_name in parser.sections():
        section = parser[section_name]
        name = section_name.strip()
        if not name:
            raise ValueError("light section name must not be empty")

        light_type = section.get("type", "").strip().lower()
        if light_type not in {"flicker", "fade", "sample"}:
            raise ValueError(
                f"[{section_name}] type must be 'flicker', 'fade' or 'sample'"
            )

        common_effect_keys = (
            "color",
            "frame_speed_ms",
            "min_brightness",
            "max_brightness",
            "flicker_period_ms",
            "start_brightness",
            "end_brightness",
            "duration_ms",
            "extend_start",
            "extend_end",
            "source_vid",
            "pixel_x",
            "pixel_y",
        )

        if light_type == "sample":
            _reject_keys(
                section,
                tuple(key for key in common_effect_keys if key not in {"source_vid", "pixel_x", "pixel_y"}),
                light_type,
            )
            source_value = section.get("source_vid", "").strip()
            if not source_value:
                raise ValueError(f"[{section_name}] missing required key: source_vid")
            source_path = Path(source_value).expanduser()
            if not source_path.is_absolute():
                source_path = (path.parent / source_path).resolve()

            pixel_x = _get_int(section, "pixel_x")
            pixel_y = _get_int(section, "pixel_y")
            if pixel_x < 0 or pixel_y < 0:
                raise ValueError(f"[{section_name}] pixel_x and pixel_y must be non-negative")

            lights.append(
                Light(
                    name=name,
                    light_type=light_type,
                    source_vid=source_path,
                    pixel_x=pixel_x,
                    pixel_y=pixel_y,
                )
            )
            continue

        color_hex, color_rgb = _parse_color(section.get("color", ""), section_name)
        frame_speed_ms = _require_frame_speed(section)

        if light_type == "flicker":
            _reject_keys(
                section,
                (
                    "start_brightness",
                    "end_brightness",
                    "duration_ms",
                    "extend_start",
                    "extend_end",
                    "source_vid",
                    "pixel_x",
                    "pixel_y",
                ),
                light_type,
            )
            min_brightness = _get_float(section, "min_brightness")
            max_brightness = _get_float(section, "max_brightness")
            if min_brightness > max_brightness:
                raise ValueError(
                    f"[{section_name}] min_brightness cannot exceed max_brightness"
                )

            period = _get_int(section, "flicker_period_ms", DEFAULT_FLICKER_PERIOD_MS)
            if period <= 0:
                raise ValueError(f"[{section_name}] flicker_period_ms must be positive")

            lights.append(
                Light(
                    name=name,
                    light_type=light_type,
                    color_hex=color_hex,
                    color_rgb=color_rgb,
                    frame_speed_ms=frame_speed_ms,
                    min_brightness=min_brightness,
                    max_brightness=max_brightness,
                    flicker_period_ms=period,
                )
            )
        else:
            _reject_keys(
                section,
                (
                    "min_brightness",
                    "max_brightness",
                    "flicker_period_ms",
                    "source_vid",
                    "pixel_x",
                    "pixel_y",
                ),
                light_type,
            )
            start_brightness = _get_float(section, "start_brightness")
            end_brightness = _get_float(section, "end_brightness")
            duration_ms = _get_int(section, "duration_ms")
            if duration_ms <= 0:
                raise ValueError(f"[{section_name}] duration_ms must be positive")

            extend_start = _get_int(section, "extend_start", 0)
            extend_end = _get_int(section, "extend_end", 0)
            if extend_start < 0 or extend_end < 0:
                raise ValueError(f"[{section_name}] extend_start and extend_end must be non-negative")

            lights.append(
                Light(
                    name=name,
                    light_type=light_type,
                    color_hex=color_hex,
                    color_rgb=color_rgb,
                    frame_speed_ms=frame_speed_ms,
                    start_brightness=start_brightness,
                    end_brightness=end_brightness,
                    duration_ms=duration_ms,
                    extend_start=extend_start,
                    extend_end=extend_end,
                )
            )

    if not lights:
        raise ValueError("INI file must contain at least one light section")

    names = [light.name.casefold() for light in lights]
    if len(set(names)) != len(names):
        raise ValueError("light section names must be unique (case-insensitive)")

    return lights


def _brightness_to_argb(color_rgb: tuple[int, int, int], brightness: float) -> int:
    channels = tuple(
        min(255, max(0, int(math.floor(channel * brightness + 0.5))))
        for channel in color_rgb
    )
    # ColorVid stores a 32-bit ARGB word; the supplied files use a zero alpha byte.
    return (channels[0] << 16) | (channels[1] << 8) | channels[2]


def _build_flicker_colors(light: Light) -> list[int]:
    """Build a repeating sine-wave sequence between minimum and maximum brightness."""
    assert light.color_rgb is not None
    assert light.frame_speed_ms is not None
    assert light.min_brightness is not None
    assert light.max_brightness is not None
    assert light.flicker_period_ms is not None

    if math.isclose(light.min_brightness, light.max_brightness, abs_tol=1e-12):
        frames = 1
    else:
        frames = max(2, int(round(light.flicker_period_ms / light.frame_speed_ms)))

    if frames > 32767:
        raise ValueError(f"[{light.name}] flicker creates too many frames ({frames})")

    colors: list[int] = []
    for frame in range(frames):
        if frames == 1:
            brightness = light.max_brightness
        else:
            phase = (2.0 * math.pi * frame / frames) + (math.pi / 2.0)
            wave = 0.5 + 0.5 * math.sin(phase)
            brightness = light.min_brightness + (
                light.max_brightness - light.min_brightness
            ) * wave
        colors.append(_brightness_to_argb(light.color_rgb, brightness))

    return colors


def _build_fade_colors(light: Light) -> list[int]:
    """Build a linear brightness transition and optional endpoint holds."""
    assert light.color_rgb is not None
    assert light.frame_speed_ms is not None
    assert light.start_brightness is not None
    assert light.end_brightness is not None
    assert light.duration_ms is not None

    if math.isclose(light.start_brightness, light.end_brightness, abs_tol=1e-12):
        frames = 1
    else:
        # The first and last frames represent the exact start and end brightness.
        frames = max(2, int(round(light.duration_ms / light.frame_speed_ms)))

    if frames > 32767:
        raise ValueError(f"[{light.name}] fade creates too many frames ({frames})")

    colors: list[int] = []
    for frame in range(frames):
        if frames == 1:
            brightness = light.start_brightness
        else:
            progress = frame / (frames - 1)
            brightness = light.start_brightness + (
                light.end_brightness - light.start_brightness
            ) * progress
        colors.append(_brightness_to_argb(light.color_rgb, brightness))

    # Round up so each requested hold lasts at least the requested milliseconds.
    start_hold_frames = (light.extend_start + light.frame_speed_ms - 1) // light.frame_speed_ms
    end_hold_frames = (light.extend_end + light.frame_speed_ms - 1) // light.frame_speed_ms
    colors = [colors[0]] * start_hold_frames + colors + [colors[-1]] * end_hold_frames

    if len(colors) > 32767:
        raise ValueError(f"[{light.name}] fade including endpoint holds creates too many frames")
    return colors


def _read_u16(data: bytes, offset: int, what: str) -> tuple[int, int]:
    if offset + 2 > len(data):
        raise ValueError(f"truncated VID while reading {what}")
    return struct.unpack_from("<H", data, offset)[0], offset + 2


def _read_u32(data: bytes, offset: int, what: str) -> tuple[int, int]:
    if offset + 4 > len(data):
        raise ValueError(f"truncated VID while reading {what}")
    return struct.unpack_from("<I", data, offset)[0], offset + 4


def _read_vid_chunks(data: bytes) -> dict[bytes, list[bytes]]:
    if len(data) < 12 or data[:4] != CONTAINER_MAGIC:
        raise ValueError("source file is not a RES container")
    declared_size = struct.unpack_from("<I", data, 4)[0]
    if data[8:12] != RESOURCE_TYPE:
        raise ValueError("source resource is not a VID file")
    declared_end = 8 + declared_size
    if declared_end > len(data) or declared_end < 12:
        raise ValueError("source VID has an invalid container size")

    chunks: dict[bytes, list[bytes]] = {}
    offset = 12
    while offset < declared_end:
        if offset + 8 > declared_end:
            raise ValueError("truncated VID chunk header")
        chunk_id = data[offset : offset + 4]
        chunk_size = struct.unpack_from("<I", data, offset + 4)[0]
        body_start = offset + 8
        body_end = body_start + chunk_size
        if body_end > declared_end:
            raise ValueError(f"chunk {chunk_id!r} extends beyond the VID container")
        if body_start + 4 > body_end:
            raise ValueError(f"chunk {chunk_id!r} has no header")

        flags = struct.unpack_from("<I", data, body_start)[0]
        if flags & CHUNK_FLAGS:
            if body_start + 12 > body_end:
                raise ValueError(f"chunk {chunk_id!r} has a truncated extended header")
            record_count = struct.unpack_from("<I", data, body_start + 8)[0]
            records_offset = body_start + 12
        else:
            record_count = flags
            records_offset = body_start + 4

        records: list[bytes] = []
        cursor = records_offset
        for _ in range(record_count):
            record_size, cursor = _read_u32(data, cursor, f"{chunk_id!r} record size")
            record_end = cursor + record_size
            if record_end > body_end:
                raise ValueError(f"chunk {chunk_id!r} contains a truncated record")
            records.append(data[cursor:record_end])
            cursor = record_end

        chunks.setdefault(chunk_id, []).extend(records)
        # Chunk sizes exclude an optional pad byte; chunks are word-aligned.
        offset = body_end + (chunk_size & 1)

    return chunks


def _decode_palette(image_flags: int, palette_data: bytes | None) -> tuple[tuple[int, int, int], ...] | None:
    if not (image_flags & 0x08):
        return None
    if palette_data is None:
        raise ValueError("source VID has palette flags but no PAL chunk")

    use_bgra = bool(image_flags & 0x10)
    expected_size = 1024 if use_bgra else 768
    if len(palette_data) != expected_size:
        raise ValueError(
            f"source VID palette has {len(palette_data)} bytes; expected {expected_size}"
        )

    palette: list[tuple[int, int, int]] = []
    if use_bgra:
        for index in range(256):
            b, g, r, _a = palette_data[index * 4 : index * 4 + 4]
            palette.append((r, g, b))
    else:
        for index in range(256):
            r, g, b = palette_data[index * 3 : index * 3 + 3]
            palette.append((r, g, b))
    return tuple(palette)


def _load_sprite_vid(path: Path) -> SpriteVid:
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"cannot read source VID {path}: {exc}") from exc

    chunks = _read_vid_chunks(data)
    head_records = chunks.get(CHUNK_HEAD, [])
    if len(head_records) != 1 or len(head_records[0]) != 10:
        raise ValueError("source VID must contain exactly one 10-byte HEAD record")

    image_flags, frame_speed_ms, frame_count, width, height = struct.unpack(
        "<HHhhh", head_records[0]
    )
    if frame_count <= 0 or width <= 0 or height <= 0:
        raise ValueError("source VID has invalid frame count or dimensions")
    if frame_speed_ms == 0:
        raise ValueError("source VID has an invalid zero frame_speed_ms")

    if image_flags & 0x80:
        raise ValueError("sample source must be a pixel-based sprite VID, not a ColorVid")
    if image_flags & 0x20:
        raise ValueError("sample source is a texture/ground VID; only sprite VIDs are supported")
    if image_flags & 0x100:
        raise ValueError(
            "sample source uses arithmetic-compressed frames (HEAD flag 0x100), "
            "which this generator does not currently decode"
        )

    frame_records = tuple(chunks.get(CHUNK_DATA, []))
    if len(frame_records) != frame_count:
        raise ValueError(
            f"source VID HEAD declares {frame_count} frames, "
            f"but DATA contains {len(frame_records)} records"
        )

    palette_data_records = chunks.get(CHUNK_PALETTE, [])
    palette_data = palette_data_records[0] if palette_data_records else None
    if len(palette_data_records) > 1:
        raise ValueError("source VID contains more than one PAL record")
    palette = _decode_palette(image_flags, palette_data)

    return SpriteVid(
        image_flags=image_flags,
        frame_speed_ms=frame_speed_ms,
        frame_count=frame_count,
        width=width,
        height=height,
        palette=palette,
        frame_records=frame_records,
    )


def _rgb565_to_rgb(value: int) -> tuple[int, int, int]:
    red = (value >> 11) & 0x1F
    green = (value >> 5) & 0x3F
    blue = value & 0x1F
    return (
        (red << 3) | (red >> 2),
        (green << 2) | (green >> 4),
        (blue << 3) | (blue >> 2),
    )


def _frame_pixel_rgb(
    record: bytes,
    image_flags: int,
    palette: tuple[tuple[int, int, int], ...] | None,
    width: int,
    height: int,
    pixel_x: int,
    pixel_y: int,
    frame_index: int,
) -> tuple[int, int, int]:
    if len(record) < 4:
        raise ValueError(f"frame {frame_index} is too short to contain a sprite header")

    # Sprite records start with an internal size, followed by shadow points and RLE rows.
    inner_size = struct.unpack_from("<I", record, 0)[0]
    if inner_size == 2:
        raise ValueError("internal error: frame references must be resolved by caller")
    if len(record) < 10:
        raise ValueError(f"frame {frame_index} is too short to contain a sprite header")
    if inner_size > len(record) - 4:
        raise ValueError(f"frame {frame_index} has an invalid internal data size")
    offset = 4

    shadow_count, offset = _read_u16(record, offset, f"frame {frame_index} shadow count")
    shadow_bytes = shadow_count * 6
    if offset + shadow_bytes > len(record):
        raise ValueError(f"frame {frame_index} has truncated shadow points")
    offset += shadow_bytes
    top, offset = _read_u16(record, offset, f"frame {frame_index} top row")
    line_count, offset = _read_u16(record, offset, f"frame {frame_index} row count")

    if top + line_count > height:
        raise ValueError(f"frame {frame_index} RLE rows exceed source VID height")

    has_pixel_height = bool(image_flags & 0x04)
    is_paletted = palette is not None
    target_rgb = (0, 0, 0)

    for row_index in range(line_count):
        x_position = 0
        y_position = top + row_index
        while True:
            if offset + 2 > len(record):
                raise ValueError(f"frame {frame_index} row {row_index} has no RLE terminator")
            skip, count = record[offset], record[offset + 1]
            offset += 2
            if skip == 0 and count == 0:
                break

            x_position += skip
            if has_pixel_height:
                height_bytes = count * 2
                if offset + height_bytes > len(record):
                    raise ValueError(f"frame {frame_index} has truncated pixel heights")
                offset += height_bytes

            bytes_per_pixel = 1 if is_paletted else 2
            pixel_bytes = count * bytes_per_pixel
            if offset + pixel_bytes > len(record):
                raise ValueError(f"frame {frame_index} has truncated pixel run")

            if y_position == pixel_y and x_position <= pixel_x < x_position + count:
                relative_x = pixel_x - x_position
                if is_paletted:
                    assert palette is not None
                    palette_index = record[offset + relative_x]
                    target_rgb = palette[palette_index]
                else:
                    pixel_value = struct.unpack_from("<H", record, offset + relative_x * 2)[0]
                    target_rgb = _rgb565_to_rgb(pixel_value)

            offset += pixel_bytes
            x_position += count
            if x_position > width:
                raise ValueError(f"frame {frame_index} row {row_index} exceeds source VID width")

    return target_rgb


def sample_vid_pixel(path: Path, pixel_x: int, pixel_y: int) -> tuple[int, list[int]]:
    """Sample one canvas pixel from every frame of an uncompressed sprite VID."""
    source = _load_sprite_vid(path)
    if pixel_x >= source.width or pixel_y >= source.height:
        raise ValueError(
            f"sample coordinate ({pixel_x}, {pixel_y}) is outside source VID "
            f"dimensions {source.width}x{source.height}"
        )

    frame_colors: list[int] = []
    for frame_index, record in enumerate(source.frame_records):
        if len(record) < 4:
            raise ValueError(f"frame {frame_index} is too short to contain its size field")
        frame_data_size = struct.unpack_from("<I", record, 0)[0]
        if frame_data_size == 2:
            if len(record) < 6:
                raise ValueError(f"frame {frame_index} has a truncated frame reference")
            referenced_frame = struct.unpack_from("<H", record, 4)[0]
            if referenced_frame >= frame_index:
                raise ValueError(
                    f"frame {frame_index} references non-previous frame {referenced_frame}"
                )
            rgb = ((frame_colors[referenced_frame] >> 16) & 0xFF,
                   (frame_colors[referenced_frame] >> 8) & 0xFF,
                   frame_colors[referenced_frame] & 0xFF)
        else:
            rgb = _frame_pixel_rgb(
                record,
                source.image_flags,
                source.palette,
                source.width,
                source.height,
                pixel_x,
                pixel_y,
                frame_index,
            )
        frame_colors.append((rgb[0] << 16) | (rgb[1] << 8) | rgb[2])

    return source.frame_speed_ms, frame_colors


def _build_colors(light: Light) -> tuple[int, list[int]]:
    if light.light_type == "flicker":
        assert light.frame_speed_ms is not None
        return light.frame_speed_ms, _build_flicker_colors(light)
    if light.light_type == "fade":
        assert light.frame_speed_ms is not None
        return light.frame_speed_ms, _build_fade_colors(light)
    if light.light_type == "sample":
        assert light.source_vid is not None
        assert light.pixel_x is not None and light.pixel_y is not None
        return sample_vid_pixel(light.source_vid, light.pixel_x, light.pixel_y)
    raise ValueError(f"[{light.name}] unsupported light type: {light.light_type}")


def _make_chunk(chunk_id: bytes, payload: bytes) -> bytes:
    record = struct.pack("<I", len(payload)) + payload
    chunk_header = struct.pack("<III", CHUNK_FLAGS, 0, 1)
    chunk_body = chunk_header + record
    return chunk_id + struct.pack("<I", len(chunk_body)) + chunk_body


def build_vid(colors_argb: Iterable[int], frame_speed_ms: int) -> bytes:
    """Build a little-endian RES/VID ColorVid container."""
    colors = list(colors_argb)
    if not colors:
        raise ValueError("at least one frame color is required")
    if len(colors) > 32767:
        raise ValueError("ColorVid frame count cannot exceed 32767")
    if not 1 <= frame_speed_ms <= 65535:
        raise ValueError("frame_speed_ms must be between 1 and 65535")

    head_record = struct.pack(
        "<HHhhh",
        COLOR_VID_FLAGS,
        frame_speed_ms,
        len(colors),
        HEAD_WIDTH,
        HEAD_HEIGHT,
    )
    data_record = struct.pack(f"<{len(colors)}I", *colors)
    body = _make_chunk(CHUNK_HEAD, head_record) + _make_chunk(CHUNK_DATA, data_record)
    return CONTAINER_MAGIC + struct.pack("<I", len(body) + 4) + RESOURCE_TYPE + body


def _slug(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_-").lower()
    return slug or "light"


def generate(ini_path: Path, output_dir: Path | None = None) -> list[Path]:
    lights = load_config(ini_path)
    target = output_dir if output_dir is not None else Path("generated_lights")
    target.mkdir(parents=True, exist_ok=True)

    used: set[str] = set()
    written: list[Path] = []
    for light in lights:
        slug = _slug(light.name)
        if slug in used:
            raise ValueError(f"light names produce a duplicate output filename: {light.name!r}")
        used.add(slug)

        frame_speed_ms, colors = _build_colors(light)
        vid = build_vid(colors, frame_speed_ms)
        frames = len(colors)
        path = target / f"{slug}-[{frames}F].vid"
        path.write_bytes(vid)
        written.append(path)

    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate Locoland ColorVid light .vid files from an INI file."
    )
    parser.add_argument("ini", type=Path, help="input INI file")
    parser.add_argument(
        "-o",
        "--output",
        "--output-dir",
        dest="output_dir",
        type=Path,
        default=Path("generated_lights"),
        help="directory for generated .vid files (default: generated_lights)",
    )
    args = parser.parse_args(argv)

    try:
        outputs = generate(args.ini, args.output_dir)
    except (OSError, ValueError, configparser.Error, struct.error) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    for path in outputs:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
