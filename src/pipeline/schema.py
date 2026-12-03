"""
One place that defines how detector class names map onto the stretch table.

Why this exists: the detector can have different class sets
    rdd4 (runs 1-3): longitudinal_crack, transverse_crack, alligator_crack, pothole
    idd4 (run 4)   : crack, manhole, patch, pothole
and the stretch table / optimizer / report must work with BOTH. Before this file, detect_stretches only knew the
rdd4 names, so a 'crack' detection was silently dropped from the damage score, and 'manhole'/'patch' detections
(which are NOT damage) were counted in the worst severity.
"""
import re

CRACK_TYPES = ("longitudinal_crack", "transverse_crack", "alligator_crack")
NON_DAMAGE = ("manhole", "patch")

# provisional weights for the 0-100 damage score (potholes most safety-critical).
# a merged 'crack' gets the mean of the three crack-type weights.
CLASS_WEIGHT = {"pothole": 3.0, "alligator_crack": 2.0, "longitudinal_crack": 1.0, "transverse_crack": 1.0,
                "crack": 4.0 / 3.0}

_ALIAS = {"pothole": "pothole", "potholes": "pothole", "pot_hole": "pothole",
          "crack": "crack", "cracks": "crack", "road_damage": "crack",
          "longitudinal_crack": "longitudinal_crack", "transverse_crack": "transverse_crack",
          "alligator_crack": "alligator_crack",
          "manhole": "manhole", "man_hole": "manhole", "drain": "manhole", "sewer_cover": "manhole",
          "patch": "patch", "repair": "patch", "repair_patch": "patch"}


def canonical(name: str) -> str:
    """Model class name -> canonical name (unknown names are returned lower-cased, unchanged)."""
    k = re.sub(r"[\s\-]+", "_", str(name).strip().lower())
    return _ALIAS.get(k, k)


def group_of(name: str) -> str:
    """'pothole' | 'crack' | 'manhole' | 'patch' | 'other' (every crack type belongs to the 'crack' group)."""
    c = canonical(name)
    if c in CRACK_TYPES or c == "crack":
        return "crack"
    return c if c in ("pothole", "manhole", "patch") else "other"


def is_damage(name: str) -> bool:
    return group_of(name) in ("pothole", "crack")
