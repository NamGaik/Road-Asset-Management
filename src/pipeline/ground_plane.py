"""
Real-world size of a road defect from a forward-facing camera (flat-road, pinhole model).

For a point on the road surface imaged at row y (pixels), below the horizon row y_h, a camera h metres above the road gives
    depth Z = f*h / (y - y_h)          lateral offset X = (x - cx) * h / (y - y_h)
so a box's WIDTH on the road is
    width_m = (x2 - x1) * h / (y2 - y_h)          <- the focal length f cancels out!
Only two numbers are needed: the camera height h and the horizon row y_h. Use `calibrate_height` to fit h from objects
of known size (e.g. manhole covers) instead of guessing it.

Limits (state them in the report): flat road, no camera pitch/roll beyond what `horizon_frac` absorbs, the box is only as
tight as the detector's box, and DEPTH of a pothole cannot be measured from video at all.
"""
import math
from statistics import median


def est_width_m(x1, x2, y2, img_w, img_h, cam_height_m, horizon_frac, min_dy_frac=0.02):
    """Box coordinates in PIXELS. Returns NaN when the box bottom is at/above the horizon (not on the road plane)."""
    dy = y2 - horizon_frac * img_h
    if dy <= min_dy_frac * img_h:
        return float("nan")
    return (x2 - x1) * cam_height_m / dy


def calibrate_height(samples, known_width_m, horizon_frac):
    """samples: [(box_w_px, y2_px, img_h_px)] of objects with the SAME known real width (e.g. manhole covers).
    Returns (cam_height_m, spread) where spread = (q25, q75) of the per-object heights - a wide spread means the
    'known width' assumption (or the horizon) is poor."""
    hs = []
    for w_px, y2, img_h in samples:
        dy = y2 - horizon_frac * img_h
        if dy > 0.02 * img_h and w_px > 0:
            hs.append(known_width_m * dy / w_px)
    if not hs:
        raise ValueError("no usable samples")
    hs.sort()
    q = lambda p: hs[min(len(hs) - 1, int(p * len(hs)))]
    return median(hs), (q(0.25), q(0.75))


def width_class(width_m, small_max_m, medium_max_m):
    """Width-only class using cut-offs taken from the code's pothole definition (see src.rag.report). NaN -> None."""
    if width_m is None or (isinstance(width_m, float) and math.isnan(width_m)):
        return None
    return "small" if width_m <= small_max_m else "medium" if width_m <= medium_max_m else "large"
