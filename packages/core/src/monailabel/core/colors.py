# Copyright (c) MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Named anatomical display colors with a fallback for non-anatomical labels.

Reference: Slicer's GenericAnatomyColors table, bundled from Slicer 5.12.4.
These are display conventions, not a DICOM requirement or model class IDs.
"""

import colorsys
import re
import zlib
from collections.abc import Iterable
from functools import lru_cache
from importlib.resources import files

FALLBACK_COLORS = ("#3f9c80", "#d5a654", "#7d85b7", "#ce8175", "#619fb5")

# Names that the table lists under another name.
ALIASES = {
    "kidney": "right kidney",
    "bladder": "urinary bladder",
    "small intestine": "small bowel",
    "gall bladder": "gallbladder",
    "left lung upper lobe": "superior lobe of left lung",
    "left lung lower lobe": "inferior lobe of left lung",
    "right lung upper lobe": "superior lobe of right lung",
    "right lung middle lobe": "middle lobe of right lung",
    "right lung lower lobe": "inferior lobe of right lung",
    "left clavicula": "left clavicle",
    "right clavicula": "right clavicle",
    "pulmonary vein": "pulmonary venous system",
}

# A name that the table does not list takes the color of its family there, a shade apart
# from the family's other members: the words that mark the family, and the table's name
# for it. The first family that fits is the one.
FAMILIES = (
    ("vertebrae? c\\d+", "cervical vertebral column"),
    ("vertebrae? t\\d+", "thoracic vertebral column"),
    ("vertebrae? l\\d+", "lumbar vertebral column"),
    ("vertebrae?|sacrum|coccyx", "bone"),
    ("ribs?", "ribs"),
    ("humerus|scapula|radius|ulna", "skeleton of upper limb"),
    ("femur|tibia|fibula|patella", "skeleton of lower limb"),
    ("cartilages?|intervertebral discs?", "cartilage"),
    ("cyst", "cyst"),
    ("tumou?r", "mass"),
    ("atrial appendage", "left atrium"),
    ("artery|arteries|brachiocephalic trunk", "artery"),
    ("veins?|vena|venae", "vein"),
    ("gluteus|iliopsoas", "muscles of lower limb"),
    ("muscles?|autochthon", "muscle"),
    ("bones?", "bone"),
)
# How far the members of a family lie apart: this many shades over this much lightness.
SHADES = 12
SPREAD = 0.2


def normalize(name: str) -> str:
    return " ".join(name.casefold().replace("_", " ").replace("-", " ").split())


@lru_cache(maxsize=1)
def anatomical_colors() -> dict[str, str]:
    source = files("monailabel.core").joinpath("resources/GenericAnatomyColors.txt")
    colors = {}
    for line in source.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        _, name, red, green, blue, _ = line.split()
        colors[normalize(name)] = f"#{int(red):02x}{int(green):02x}{int(blue):02x}"
    return colors


def anatomy_color(name: str) -> str | None:
    """The standard color of an anatomy name: the table's, or a shade of its family's there.

    None when the table has neither the name nor a family for it.
    """
    name = normalize(name)
    # Models commonly put laterality after the name.
    words = name.split()
    if words and words[-1] in {"left", "right"}:
        name = " ".join([words[-1], *words[:-1]])
    name = ALIASES.get(name, name)
    table = anatomical_colors()
    if name in table:
        return table[name]
    for marks, family in FAMILIES:
        if re.search(rf"\b(?:{marks})\b", name):
            return shade(table[family], name)
    return None


def shade(color: str, name: str) -> str:
    """One member's shade of its family's color. The same name always gets the same one.

    A numbered member such as a vertebra or a rib takes its place by its number, so that
    neighbors lie several shades apart, and any other by its name. Left and right of
    one member differ a little in hue. The order of the words does not count, so
    "rib_left_3" and "Left rib 3" are one color.
    """
    words = name.split()
    side = ("right" in words) - ("left" in words)
    numbers = re.findall(r"\d+", name)
    rest = " ".join(sorted(word for word in words if word not in {"left", "right"}))
    step = int(numbers[-1]) if numbers else zlib.crc32(rest.encode())
    red, green, blue = (int(color[index : index + 2], 16) / 255 for index in (1, 3, 5))
    hue, lightness, saturation = colorsys.rgb_to_hls(red, green, blue)
    # The shades lie around the family's color, and inside what shows on a white page.
    darkest = min(max(lightness - SPREAD / 2, 0.3), 0.9 - SPREAD)
    lightness = darkest + SPREAD * ((step * 5) % SHADES) / (SHADES - 1)
    hue = (hue + 0.02 * side) % 1
    return "#" + "".join(
        f"{round(part * 255):02x}" for part in colorsys.hls_to_rgb(hue, lightness, saturation)
    )


def standard_colors(names: Iterable[str]) -> dict[str, str]:
    """Each of these names that has a standard anatomy color, with it.

    This is the color a name is shown in before it is a label, and `default_color` gives
    the label the same one when it is added.
    """
    return {name: color for name in names if (color := anatomy_color(name))}


def default_color(name: str, identifier: int) -> str:
    if identifier == 0:
        return "#000000"
    return anatomy_color(name) or FALLBACK_COLORS[(identifier - 1) % len(FALLBACK_COLORS)]
