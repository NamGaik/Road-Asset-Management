"""
Load IDD Multimodal (Primary) frames + GPS and split each drive into fixed-length road stretches.

Input layout (as extracted):
    <idd_root>/primary/d0/leftCamImgs/0000000.jpg ...
    <idd_root>/primary/d0/train.csv, val.csv   -> timestamp,image_idx,latitude,longitude,altitude
    <idd_root>/primary/d0/test.csv             -> timestamp,image_idx   (no GPS; skipped)

Outputs (in --out):
    frames.csv     one row per GPS-tagged frame: drive, image_idx, image_path, time_s,
                   lat, lon, alt, step_m, cum_dist_m, speed_kmph, stretch_id
    stretches.csv  one row per stretch: stretch_id, drive, start/end lat-lon, length_m,
                   n_frames, first/last image   (the identity columns of the stretch table)
    route_map.html (optional, if folium is installed) map of all drives coloured by stretch

Usage (laptop, no GPU needed):
    python -m src.data.idd_loader --idd-root "C:/Datasets/idd_multimodal" --out data/idd_stretches
"""
import argparse
import math
from pathlib import Path

import pandas as pd

EARTH_R = 6371000.0  # metres


def haversine_m(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_R * math.asin(math.sqrt(a))


def ts_to_seconds(ts: str) -> float:
    """'09-00-31-289685' -> seconds since midnight."""
    h, m, s, us = ts.split("-")
    return int(h) * 3600 + int(m) * 60 + int(s) + int(us) / 1e6


def load_drive(drive_dir: Path) -> pd.DataFrame:
    parts = []
    for split in ("train", "val"):                      # test.csv has no GPS
        f = drive_dir / f"{split}.csv"
        if f.exists():
            df = pd.read_csv(f, dtype={"image_idx": str, "timestamp": str})
            df["source_split"] = split
            parts.append(df)
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True)
    df["image_idx"] = df["image_idx"].str.zfill(7)      # '3141' -> '0003141'
    df["drive"] = drive_dir.name
    df["image_path"] = [str(drive_dir / "leftCamImgs" / f"{i}.jpg") for i in df["image_idx"]]
    df["time_s"] = df["timestamp"].map(ts_to_seconds)
    df = df.sort_values("image_idx").reset_index(drop=True)

    # distance between consecutive frames, cumulative distance, speed
    steps = [0.0] + [haversine_m(a, b, c, d) for a, b, c, d in zip(
        df.latitude[:-1], df.longitude[:-1], df.latitude[1:], df.longitude[1:])]
    df["step_m"] = steps
    df["cum_dist_m"] = df["step_m"].cumsum()
    dt = df["time_s"].diff().fillna(0).replace(0, float("nan"))
    df["speed_kmph"] = (df["step_m"] / dt * 3.6).fillna(0)
    df["image_exists"] = [Path(p).exists() for p in df["image_path"]]
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--idd-root", required=True, help="folder containing primary/")
    ap.add_argument("--out", default="data/idd_stretches")
    ap.add_argument("--stretch-m", type=float, default=100.0, help="stretch length in metres")
    ap.add_argument("--max-jump-m", type=float, default=30.0,
                    help="flag GPS jumps larger than this between consecutive frames")
    args = ap.parse_args()

    root = Path(args.idd_root) / "primary"
    if not root.exists():
        # e.g. zip extracted as <idd_root>/idd_multimodal/primary
        hits = sorted(p for p in Path(args.idd_root).rglob("primary") if p.is_dir())
        if not hits:
            raise SystemExit(f"Could not find a 'primary' folder under {args.idd_root}")
        root = hits[0]
        print(f"Using {root}")
    drives = sorted(d for d in root.iterdir() if d.is_dir() and (d / "train.csv").exists())
    if not drives:
        raise SystemExit(f"No drive folders with train.csv under {root}")

    frames = []
    for d in drives:
        df = load_drive(d)
        df["stretch_id"] = [f"{d.name}-S{int(x // args.stretch_m):03d}" for x in df["cum_dist_m"]]
        frames.append(df)
        jumps = int((df["step_m"] > args.max_jump_m).sum())
        print(f"{d.name}: {len(df)} GPS-tagged frames | {df['cum_dist_m'].iloc[-1] / 1000:.2f} km | "
              f"{(df['time_s'].iloc[-1] - df['time_s'].iloc[0]) / 60:.1f} min | "
              f"max speed {df['speed_kmph'].max():.0f} km/h | GPS jumps >{args.max_jump_m:.0f} m: {jumps} | "
              f"missing images: {int((~df['image_exists']).sum())}")
    frames = pd.concat(frames, ignore_index=True)

    stretches = (frames.groupby(["drive", "stretch_id"], sort=True)
                 .agg(start_lat=("latitude", "first"), start_lon=("longitude", "first"),
                      end_lat=("latitude", "last"), end_lon=("longitude", "last"),
                      start_m=("cum_dist_m", "min"), end_m=("cum_dist_m", "max"),
                      n_frames=("image_idx", "size"),
                      first_image=("image_idx", "first"), last_image=("image_idx", "last"))
                 .reset_index())
    stretches["length_m"] = (stretches["end_m"] - stretches["start_m"]).round(1)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    frames.to_csv(out / "frames.csv", index=False)
    stretches.to_csv(out / "stretches.csv", index=False)
    print(f"\nTotal: {len(frames)} frames, {len(stretches)} stretches of ~{args.stretch_m:.0f} m, "
          f"{frames.groupby('drive')['cum_dist_m'].max().sum() / 1000:.2f} km")
    print(f"Saved {out / 'frames.csv'} and {out / 'stretches.csv'}")

    try:
        import folium
        m = folium.Map(location=[frames.latitude.mean(), frames.longitude.mean()], zoom_start=14,
                   tiles="Esri.WorldStreetMap")  # OSM tiles refuse pages opened from a file (HTTP 403)
        palette = ["#1D9E75", "#378ADD", "#BA7517", "#7F77DD"]
        for _, s in stretches.iterrows():
            sub = frames[frames.stretch_id == s.stretch_id]
            idx = int(s.stretch_id.split("-S")[1])
            folium.PolyLine(sub[["latitude", "longitude"]].values.tolist(), weight=5,
                            color=palette[idx % len(palette)],
                            tooltip=f"{s.stretch_id} ({s.length_m:.0f} m, {s.n_frames} frames)").add_to(m)
        m.save(str(out / "route_map.html"))
        print(f"Saved {out / 'route_map.html'} (open it in a browser)")
    except ImportError:
        print("(Install folium to also get a map: pip install folium)")


if __name__ == "__main__":
    main()
