import sys
import json
from pathlib import Path

if len(sys.argv) != 2:
    print("Usage: python mod_objects_cleanup.py path/to/mod/objects/folder")
    sys.exit(1)

path = Path(sys.argv[1])

if not path.exists() or not path.is_dir():
    print("Path to mod is incorrect")
    sys.exit(1)

FIELD_VALUES = {
    "flags": "0",
    "maxHp": 0,
    "speedZ": 0,
    "acceleration": 999999,
    "deceleration": 999999,
    "weaponIndex": 0,
    "damageRadius": 0,
    "damage": 0,
    "linkOffsetX": 0,
    "linkOffsetY": 0,
    "linkOffsetZ": 0,
    "linkNvid": 0,
    "altitude": 0,
    "nDir": 1,
    "gammaR": 0,
    "gammaG": 0,
    "gammaB": 0,
    "gammaA": 0,
    "scaleX": 1,
    "scaleY": 1,
    "scaleZ": 1,
    "speed": 0,
    "moveMask": "0x0"
}

ANIMATION_VALUES = {
    "sfx": 0,
    "childForward": 0,
    "childSide": 0,
    "childZ": 0,
    "childNvid": 0
}

for file_path in path.rglob("*.json"):
    with open(file_path, "r", encoding = "utf-8") as file:
        data = json.load(file)
    
    changed = False

    for field, value in FIELD_VALUES.items():
        if data.get(field) == value:
            data.pop(field, None)
            changed = True

    animations = data.get("animations")
    if isinstance(animations, dict):
        animations = {
            k: v for k, v in animations.items()
            if not (isinstance(v, dict) and v.get("frames") == 0)
        }

        if len(animations) == 0:
            animations = None
        else:
            for _, entry in animations.items():
                for field, value in ANIMATION_VALUES.items():
                    if entry.get(field) == value:
                        entry.pop(field, None)
                if "childNvid" not in entry:
                    entry.pop("childCount", None)
        
        data["animations"] = animations
        changed = True

    if changed:
        with open(file_path, "w", encoding = "utf-8") as file:
            json.dump(data, file, indent = 2, ensure_ascii = False)
        print(f"Cleaned: {file_path}")