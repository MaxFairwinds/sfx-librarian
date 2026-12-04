"""UCS filename parsing: CatID_FXName_CreatorID_SourceID.

Only the top-level category codes are listed here. They are used to recognise
a UCS CatID at the start of a filename and to label its category when the file
carries no embedded category of its own.
"""
from __future__ import annotations

import re

CATEGORY_CODES = {
    "AIR": "AIR", "AERO": "AIRCRAFT", "ALRM": "ALARMS", "AMB": "AMBIENCE", "ANML": "ANIMALS",
    "ARCH": "ARCHIVED", "BEEP": "BEEPS", "BELL": "BELLS", "BIRD": "BIRDS", "BOAT": "BOATS",
    "BLLT": "BULLETS", "TOON": "CARTOON", "CERM": "CERAMICS", "CHAIN": "CHAINS",
    "CHEM": "CHEMICALS", "CLOCK": "CLOCKS", "CLOTH": "CLOTH", "COMM": "COMMUNICATIONS",
    "COMP": "COMPUTERS", "CREA": "CREATURES", "CRWD": "CROWDS", "DSGN": "DESIGNED",
    "DEST": "DESTRUCTION", "DIRT": "DIRT & SAND", "DOOR": "DOORS", "DRWR": "DRAWERS",
    "ELEC": "ELECTRICITY", "EQUIP": "EQUIPMENT", "EXPL": "EXPLOSIONS", "FART": "FARTS",
    "FGHT": "FIGHT", "FIRE": "FIRE", "FRWK": "FIREWORKS", "FOLY": "FOLEY", "FOOD": "FOOD & DRINK",
    "FEET": "FOOTSTEPS", "GAME": "GAMES", "GEO": "GEOTHERMAL", "GLAS": "GLASS", "GORE": "GORE",
    "GUN": "GUNS", "HORN": "HORNS", "HMN": "HUMAN", "ICE": "ICE", "LASR": "LASERS",
    "LETH": "LEATHER", "LIQ": "LIQUID & MUD", "MACH": "MACHINES", "MAGIC": "MAGIC",
    "MECH": "MECHANICAL", "METL": "METAL", "MOTR": "MOTORS", "MOVE": "MOVEMENT",
    "MUSC": "MUSICAL", "NATD": "NATURAL DISASTER", "OBJ": "OBJECTS", "PAPR": "PAPER",
    "PLAS": "PLASTIC", "RAIN": "RAIN", "ROBT": "ROBOTS", "ROCK": "ROCKS", "ROPE": "ROPE",
    "RUBR": "RUBBER", "SCI": "SCIFI", "SNOW": "SNOW", "SPRT": "SPORTS", "SWSH": "SWOOSHES",
    "TOOL": "TOOLS", "TOY": "TOYS", "TRN": "TRAINS", "UI": "USER INTERFACE",
    "VEGE": "VEGETATION", "VEH": "VEHICLES", "VOX": "VOICES", "WATR": "WATER",
    "WEAP": "WEAPONS", "WTHR": "WEATHER", "WHST": "WHISTLES", "WNDW": "WINDOWS",
    "WIND": "WIND", "WING": "WINGS", "WOOD": "WOOD",
}
_CODES_LONGEST_FIRST = sorted(CATEGORY_CODES, key=len, reverse=True)
_SUB = re.compile(r"^(?:[A-Z][a-z0-9]{1,5}|[A-Z0-9]{1,4})?$")


def split_catid(cat_id: str) -> tuple[str, str] | None:
    """'WATRSurf' -> ('WATER', 'Surf'); None if it is not a UCS CatID."""
    for code in _CODES_LONGEST_FIRST:
        if cat_id.startswith(code) and _SUB.match(cat_id[len(code):]):
            return CATEGORY_CODES[code], cat_id[len(code):]
    return None


def parse_filename(stem: str) -> dict[str, str]:
    """Parse a UCS filename stem. Returns {} when the name does not follow UCS."""
    parts = stem.split("_")
    if len(parts) < 2:
        return {}
    cat_id = parts[0].split("-", 1)[0].strip()
    split = split_catid(cat_id)
    if not split or not parts[1].strip():
        return {}
    out = {"cat_id": cat_id, "category": split[0], "fx_name": parts[1].strip()}
    if len(parts) > 2 and parts[2].strip():
        out["creator"] = parts[2].strip()
    if len(parts) > 3 and parts[3].strip():
        out["source_id"] = parts[3].strip()
    return out
