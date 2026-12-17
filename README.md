# Locoland-Modding-Scripts

A collection of different scripts for modding Locoland. All scripts require python 3 and sometimes additional libraries.


## Mod Objects Cleanup

**Script:** `scripts/mod_objects_cleanup.py`

**Description:** That script is designed to cleanup unused fields in the mod object json files, it is very useful if you are migrating big mod from `.tsv` to `.json` with internal tools.

**Usage:** `python scripts/mod_objects_cleanup.py path/to/mod/objects/folder`


## Vid Roundtrip

**Script:** `scripts/vid_roundtrip.py`

**Description:** This is a script that allows you to edit already existing `.vid` files by decoding and encoding them (For example if you want to change the color, upscale image or do other graphical operations). It will transform `.vid` file into a two images - `file_name_color.png` and `file_name_height.png` that represents its data, and additionally it will create a `file_name.ini` file that stores all technical information for the encoding. Script can operate with normal sprites and with map terrain tiles. Original data is cropped to save space (configurable)

**Usage:** `python scripts/vid_roundtrip.py --mode {decode,encode} --vid VID --prefix PREFIX [--crop-padding CROP_PADDING]`

**Arguments:**
- `--mode` (string, mandatory), can be `decode` or `encode`, first mode will unpack `.vid` data and the second one will pack it back into `.vid`.
- `--prefix` (string, mandatory), a prefix for files to be saved, for example `/path/to/file` will result with data generated like `/path/to/file_color.png`, `/path/to/file_height.png`, etc.
- `--vid` (string, mandatory), a vid file path that will be decoded or encoded.
- `crop-padding` (integer, optional, default is 1), a small padding around cropped frame with transparent/black pixels that visually separates frames of the same `.vid` and allows to add some additional pixels if you need to.


## Guided Height Upscale

**Script:** `scripts/guided_height_upscale.py`

**Description:** That script was designed to work with height maps and color maps (made with ⁠Vid Roundtrip or any other tool) to upscale the original z-buffer (height map) using a color map as a guide.

**Dependencies:** `python -m pip install numpy Pillow opencv-python scipy scikit-image`

**Usage:** `python scripts/guided_height_upscale.py N height diffuse --seed-correction`

**Arguments:**
- `N` (integer, mandatory), the upscaling coefficient, input will be upscaled as `width x N` and `height x N`.
- `height` (string, mandatory), path to png file of height map (z-buffer texture), 8/16 bit grayscale png.
- `diffuse` (string, mandatory), path to png file of diffuse map, ARGB.
- `--seed-correction` (itself, optional), if added the result will be force corrected using original grid values. Can improve result, or do the opposite.


## VID Lightgen

**Script:** `scripts/vid_lightgen.py`

**Description:** Simple utility to generate light `.vid` files. It accepts `.ini` file as an input and will produce a list of `.vid` files based on it.

**Usage:** `python scripts/vid_lightgen.py lights.ini --output ./`

**Example of INI file:**
```ini
; Repeating sine-wave flicker. The frame rate is configured here.
[torch_flicker]
type = flicker
color = #FFB85D
frame_speed_ms = 55
min_brightness = 0.45
max_brightness = 1.0
flicker_period_ms = 568

; Linear fade-in. Endpoint holds are optional and measured in milliseconds.
[door_light_on]
type = fade
color = #FFD080
frame_speed_ms = 50
start_brightness = 0.0
end_brightness = 1.0
duration_ms = 600
extend_start = 150
extend_end = 250

; Reuse one pixel from another sprite VID for every source frame.
; The source VID path is relative to this INI file when not absolute.
[fire_sample]
type = sample
source_vid = source/fire_animation.vid
pixel_x = 18
pixel_y = 27
```