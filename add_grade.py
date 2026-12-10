"""
Dodaje kolumnę grade_pct (nachylenie terenu w %) do danych z jazd.

Użycie (Windows, w folderze ze skryptem):
    py add_grade.py
    py add_grade.py csv/all_rides.csv --window 50 --out csv/all_rides_grade.csv

Wejście:  CSV z konwertera fit_to_csv.py (kolumny ride_id, timestamp, altitude, distance)
Wyjście:  ten sam CSV z dodatkową kolumną grade_pct
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def add_grade(ride: pd.DataFrame, window_m: float) -> pd.DataFrame:
    ride = ride.sort_values("timestamp").copy()

    # tylko wiersze z wysokością i dystansem, dystans nie może maleć
    ok = ride["altitude"].notna() & ride["distance"].notna()
    ok &= ride["distance"].cummax().eq(ride["distance"])
    ride["grade_pct"] = np.nan
    sub = ride[ok]
    if len(sub) < 2:
        return ride

    # 1. wygładzenie wysokości: mediana tnie skoki GPS, średnia wygładza resztę
    alt = sub["altitude"].rolling(5, center=True, min_periods=1).median()
    alt = alt.rolling(5, center=True, min_periods=1).mean().to_numpy()
    dist = sub["distance"].to_numpy()

    # 2. wysokość "window_m metrów wcześniej" (interpolacja po dystansie)
    alt_back = np.interp(dist - window_m, dist, alt)
    grade = (alt - alt_back) / window_m * 100
    grade[dist - dist[0] < window_m] = np.nan  # początek jazdy: za krótki odcinek

    # 3. przycięcie wartości nierealnych dla roweru
    ride.loc[sub.index, "grade_pct"] = np.clip(grade, -25, 25)
    return ride


def main():
    ap = argparse.ArgumentParser(description="Dodaje nachylenie terenu (grade_pct)")
    ap.add_argument("input", nargs="?", default="csv/all_rides.csv", type=Path)
    ap.add_argument("--window", type=float, default=50, help="długość odcinka w metrach")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    if not args.input.exists():
        sys.exit(f"Nie ma pliku: {args.input}  (najpierw uruchom fit_to_csv.py)")
    out = args.out or args.input.with_name(args.input.stem + "_grade.csv")

    df = pd.read_csv(args.input, parse_dates=["timestamp"])
    parts = [add_grade(r, args.window) for _, r in df.groupby("ride_id")]
    df = pd.concat(parts, ignore_index=True)
    df.to_csv(out, index=False)

    g = df["grade_pct"]
    print(f"Zapisano {out}: {len(df)} wierszy, nachylenie policzone w {g.notna().mean()*100:.0f}%")
    print(f"Nachylenie: min {g.min():.1f}%, max {g.max():.1f}%, średnia {g.mean():.1f}%")
    for ride_id, r in df.groupby("ride_id"):
        print(f"  {ride_id}: max podjazd {r['grade_pct'].max():.1f}%, "
              f"max zjazd {r['grade_pct'].min():.1f}%")


if __name__ == "__main__":
    main()