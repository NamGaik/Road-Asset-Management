"""
Download GPS-tagged street-level image SEQUENCES from Mapillary and lay them out exactly like the IDD data,
so the existing pipeline runs on them unchanged:
    python -m src.pipeline.detect_stretches --frames <out>/frames.csv --stretches <out>/stretches.csv \
        --idd-root <out> --weights best.pt --out <where>

Needs a free Mapillary client token (mapillary.com/dashboard/developers). Pass it with the MAPILLARY_TOKEN
environment variable (preferred) or --token. The token is never printed or saved.

API limits (Mapillary docs, 2026): a /images bbox query must cover < 0.01 square degrees and returns at most
2000 images with no paging, so this script tiles your area into 0.05-degree squares and splits any tile that
returns 2000 images.

Usage:
    # 1) look first - list the sequences found, download nothing
    python -m src.data.mapillary_sequences --bbox 73.80 18.50 73.95 18.60 --out data/mapillary --list-only
    # 2) download the longest sequences
    python -m src.data.mapillary_sequences --bbox 73.80 18.50 73.95 18.60 --out data/mapillary --max-sequences 2

--bbox is minLon minLat maxLon maxLat. UNTESTED against the live API (tested with simulated responses only).
Imagery is (c) Mapillary and its contributors: check https://www.mapillary.com/terms and credit them (attribution.txt is written).
"""
import argparse
import math
import os
import time
from pathlib import Path

import pandas as pd

GRAPH = "https://graph.mapillary.com/images"
TILE_DEG = 0.05
FIELDS = "id,captured_at,geometry,sequence,is_pano,quality_score,make,model,thumb_2048_url,creator"
EARTH_R = 6371000.0


def haversine_m(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * EARTH_R * math.asin(math.sqrt(a))


def api_get(params, token, retries=4):
    import requests
    for a in range(retries):
        r = requests.get(GRAPH, params=params, headers={"Authorization": f"OAuth {token}"}, timeout=60)
        if r.status_code == 200:
            return r.json()
        if r.status_code in (429, 500, 502, 503) or "request limit" in r.text.lower():
            time.sleep(5 * 2 ** a)
            continue
        raise SystemExit(f"Mapillary API error {r.status_code}: {r.text[:300]}")
    raise SystemExit("Mapillary API kept failing (rate limit?). Try again later.")


def fetch_bytes(url, retries=3):
    import requests
    for a in range(retries):
        try:
            r = requests.get(url, timeout=60)
            if r.status_code == 200:
                return r.content
        except Exception:
            pass
        time.sleep(2 ** a)
    return None


def tiles(bbox, step=TILE_DEG):
    x0, y0, x1, y1 = bbox
    nx, ny = max(1, math.ceil(round((x1 - x0) / step, 6))), max(1, math.ceil(round((y1 - y0) / step, 6)))
    for i in range(nx):
        for j in range(ny):
            yield (x0 + i * (x1 - x0) / nx, y0 + j * (y1 - y0) / ny,
                   x0 + (i + 1) * (x1 - x0) / nx, y0 + (j + 1) * (y1 - y0) / ny)


def query_bbox(bbox, token, depth=0):
    x0, y0, x1, y1 = bbox
    data = api_get({"bbox": f"{x0:.6f},{y0:.6f},{x1:.6f},{y1:.6f}", "fields": FIELDS, "limit": 2000}, token).get("data", [])
    if len(data) >= 2000 and depth < 3:                      # capped: split into 4 and retry
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        out = []
        for b in ((x0, y0, mx, my), (mx, y0, x1, my), (x0, my, mx, y1), (mx, my, x1, y1)):
            out += query_bbox(b, token, depth + 1)
        return out
    if len(data) >= 2000:
        print("  warning: a tile is still capped at 2000 images - some images are missing")
    return data


def to_frame(records):
    rows = []
    for r in records:
        if r.get("is_pano") or not r.get("geometry") or not r.get("sequence") or not r.get("thumb_2048_url"):
            continue
        lon, lat = r["geometry"]["coordinates"]
        rows.append({"mapillary_id": r["id"], "sequence": r["sequence"], "captured_at": r["captured_at"],
                     "longitude": lon, "latitude": lat, "make": r.get("make"), "model": r.get("model"),
                     "quality": r.get("quality_score"), "url": r["thumb_2048_url"],
                     "creator": (r.get("creator") or {}).get("username")})
    return pd.DataFrame(rows).drop_duplicates("mapillary_id")


def add_distance(g):
    g = g.sort_values("captured_at").reset_index(drop=True)
    step = [0.0] + [haversine_m(a, b, c, d) for a, b, c, d in zip(g.latitude[:-1], g.longitude[:-1],
                                                                    g.latitude[1:], g.longitude[1:])]
    g["step_m"] = step
    g["cum_dist_m"] = g["step_m"].cumsum()
    return g


def summarise(df):
    rows = []
    for sid, g in df.groupby("sequence"):
        g = add_distance(g)
        rows.append({"sequence": sid, "images": len(g), "length_m": round(g.cum_dist_m.iloc[-1]),
                     "median_step_m": round(g.step_m[1:].median(), 1) if len(g) > 1 else 0,
                     "max_step_m": round(g.step_m.max()),
                     "date": pd.to_datetime(g.captured_at.iloc[0], unit="ms").strftime("%Y-%m-%d"),
                     "camera": (f"{g.make.iloc[0]} {g.model.iloc[0]}" if isinstance(g.make.iloc[0], str) else "unknown"),
                     "creator": g.creator.iloc[0] if isinstance(g.creator.iloc[0], str) else "unknown"})
    return pd.DataFrame(rows).sort_values("length_m", ascending=False).reset_index(drop=True)


def thin(g, min_step_m, max_frames):
    """drop near-duplicate frames, then cap the number of frames by even subsampling"""
    keep, last = [], None
    for i, (lat, lon) in enumerate(zip(g.latitude, g.longitude)):
        if last is None or haversine_m(last[0], last[1], lat, lon) >= min_step_m:
            keep.append(i)
            last = (lat, lon)
    g = g.iloc[keep].reset_index(drop=True)
    if len(g) > max_frames:
        g = g.iloc[[round(k) for k in pd.Series(range(max_frames)) * (len(g) - 1) / (max_frames - 1)]].reset_index(drop=True)
    return add_distance(g)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bbox", type=float, nargs=4, required=True, metavar=("MINLON", "MINLAT", "MAXLON", "MAXLAT"))
    ap.add_argument("--out", default="data/mapillary")
    ap.add_argument("--token", default=os.environ.get("MAPILLARY_TOKEN"))
    ap.add_argument("--list-only", action="store_true")
    ap.add_argument("--min-images", type=int, default=40)
    ap.add_argument("--min-length-m", type=float, default=500)
    ap.add_argument("--max-sequences", type=int, default=2)
    ap.add_argument("--max-frames", type=int, default=600, help="per sequence")
    ap.add_argument("--min-step-m", type=float, default=2.0)
    ap.add_argument("--stretch-m", type=float, default=100.0)
    ap.add_argument("--max-tiles", type=int, default=100)
    args = ap.parse_args(argv)
    if not args.token:
        raise SystemExit("No token. Set MAPILLARY_TOKEN or pass --token (free at mapillary.com/dashboard/developers).")

    tl = list(tiles(args.bbox))
    if len(tl) > args.max_tiles:
        raise SystemExit(f"Area needs {len(tl)} tiles (> --max-tiles {args.max_tiles}). Use a smaller area.")
    print(f"Querying {len(tl)} tile(s)...")
    records = []
    for k, t in enumerate(tl, 1):
        records += query_bbox(t, args.token)
        if k % 10 == 0:
            print(f"  {k}/{len(tl)} tiles")
    df = to_frame(records)
    if df.empty:
        raise SystemExit("No usable (non-panoramic) images here. Mapillary may have no coverage - try another area "
                         "(look at the coverage map on mapillary.com/app first).")
    summ = summarise(df)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summ.to_csv(out / "sequences_found.csv", index=False)
    print(f"\n{len(df)} images in {len(summ)} sequences. Longest 15:")
    print(summ.head(15).to_string(index=False))
    if args.list_only:
        print(f"\nSaved {out / 'sequences_found.csv'} (nothing downloaded).")
        return

    cand = summ[(summ.images >= args.min_images) & (summ.length_m >= args.min_length_m)].head(args.max_sequences)
    if cand.empty:
        raise SystemExit("No sequence meets --min-images / --min-length-m. Lower them or choose another area.")
    frames_all, creators = [], set()
    for d, sid in enumerate(cand.sequence):
        drive = f"m{d}"
        g = thin(add_distance(df[df.sequence == sid]), args.min_step_m, args.max_frames)
        img_dir = out / "primary" / drive / "leftCamImgs"
        img_dir.mkdir(parents=True, exist_ok=True)
        ok = []
        for i, r in g.iterrows():
            b = fetch_bytes(r.url)
            if b is None:
                continue
            idx = f"{i:07d}"
            (img_dir / f"{idx}.jpg").write_bytes(b)
            ok.append((i, idx))
        g = g.loc[[i for i, _ in ok]].copy()
        g["image_idx"] = [idx for _, idx in ok]
        g["drive"] = drive
        g = add_distance(g)
        g["time_s"] = g.captured_at / 1000.0
        dt = g.time_s.diff().replace(0, float("nan"))
        g["speed_kmph"] = (g.step_m / dt * 3.6).fillna(0)
        g["stretch_id"] = [f"{drive}-S{int(x // args.stretch_m):03d}" for x in g.cum_dist_m]
        g["image_path"] = [str(img_dir / f"{x}.jpg") for x in g.image_idx]
        frames_all.append(g)
        creators.add(str(g.creator.iloc[0]))
        print(f"{drive}: sequence {sid} -> {len(g)} frames, {g.cum_dist_m.iloc[-1] / 1000:.2f} km, "
              f"max gap {g.step_m.max():.0f} m")
    frames = pd.concat(frames_all, ignore_index=True)
    cols = ["drive", "image_idx", "image_path", "time_s", "latitude", "longitude", "step_m", "cum_dist_m",
            "speed_kmph", "stretch_id", "mapillary_id", "sequence", "captured_at", "make", "model", "creator"]
    frames[cols].to_csv(out / "frames.csv", index=False)
    st = (frames.groupby(["drive", "stretch_id"], sort=True)
          .agg(start_lat=("latitude", "first"), start_lon=("longitude", "first"),
               end_lat=("latitude", "last"), end_lon=("longitude", "last"),
               start_m=("cum_dist_m", "min"), end_m=("cum_dist_m", "max"), n_frames=("image_idx", "size"),
               first_image=("image_idx", "first"), last_image=("image_idx", "last")).reset_index())
    st["length_m"] = (st.end_m - st.start_m).round(1)
    st.to_csv(out / "stretches.csv", index=False)
    (out / "attribution.txt").write_text("Street-level imagery (c) Mapillary and its contributors "
                                         "(see https://www.mapillary.com/terms). Contributors: "
                                         + ", ".join(sorted(creators)) + "\n")
    print(f"\nSaved frames.csv, stretches.csv ({len(st)} stretches), attribution.txt in {out}/")
    print("Next: python -m src.pipeline.detect_stretches --frames {0}/frames.csv --stretches {0}/stretches.csv "
          "--idd-root {0} --weights <best.pt> --out <folder>".format(out))


if __name__ == "__main__":
    main()
