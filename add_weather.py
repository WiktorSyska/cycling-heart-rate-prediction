"""
Dodaje do jazd temperaturę powietrza (i inne dane pogodowe) z historycznych
danych meteo Open-Meteo (bezpłatne, bez klucza API).

Dla każdej jazdy pobierana jest godzinowa pogoda dla miejsca startu,
a potem interpolowana do czasu każdego wiersza.

Użycie (Windows, w folderze ze skryptem):
    py add_weather.py
    py add_weather.py --single     (jedna średnia temperatura na całą jazdę)
    py add_weather.py csv/all_rides_grade.csv --out csv/all_rides_weather.csv

Zapytania: 1 na jazdę (nie na wiersz), limit Open-Meteo to ok. 10 000 dziennie.

Dodawane kolumny:
    temp_air_c     temperatura powietrza 2 m nad ziemią [°C]
    humidity_pct   wilgotność względna [%]
    wind_kmh       prędkość wiatru 10 m nad ziemią [km/h]
    wind_dir_deg   kierunek, Z KTÓREGO wieje wiatr [°] (0 = z północy, 90 = ze wschodu)
    temp_device_c  (tylko zmiana nazwy) temperatura z zegarka, jeśli była
"""

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

HOURLY = {
    "temperature_2m": "temp_air_c",
    "relative_humidity_2m": "humidity_pct",
    "wind_speed_10m": "wind_kmh",
    "wind_direction_10m": "wind_dir_deg",
}
URLS = [
    "https://archive-api.open-meteo.com/v1/archive",   # dane archiwalne (ERA5)
    "https://api.open-meteo.com/v1/forecast",           # ostatnie dni, których nie ma jeszcze w archiwum
]


def fetch_hourly(lat: float, lon: float, start: str, end: str) -> pd.DataFrame | None:
    params = {
        "latitude": round(lat, 4), "longitude": round(lon, 4),
        "start_date": start, "end_date": end,
        "hourly": ",".join(HOURLY), "timezone": "UTC", "wind_speed_unit": "kmh",
    }
    for base in URLS:
        url = f"{base}?{urllib.parse.urlencode(params)}"
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                data = json.load(resp)["hourly"]
        except Exception as e:
            print(f"    {base.split('/')[2]}: {e}")
            continue
        df = pd.DataFrame(data)
        if df["temperature_2m"].notna().any():
            df["time"] = pd.to_datetime(df["time"], utc=True)
            return df.dropna(subset=["temperature_2m"])
    return None


def add_weather(ride: pd.DataFrame, single: bool = False) -> pd.DataFrame:
    ride = ride.copy()
    pos = ride[["lat", "lon"]].dropna() if {"lat", "lon"} <= set(ride.columns) else pd.DataFrame()
    if pos.empty:
        print("    brak GPS - pomijam")
        return ride

    lat, lon = pos["lat"].median(), pos["lon"].median()
    start = ride["timestamp"].min().strftime("%Y-%m-%d")
    end = ride["timestamp"].max().strftime("%Y-%m-%d")
    w = fetch_hourly(lat, lon, start, end)
    if w is None:
        print("    nie udało się pobrać pogody")
        return ride

    # interpolacja wartości godzinowych do czasu każdego wiersza
    t_ride = ride["timestamp"].astype("int64").to_numpy() / 1e9
    t_w = w["time"].astype("int64").to_numpy() / 1e9
    for api_name, col in HOURLY.items():
        if api_name == "wind_direction_10m":
            continue  # kierunek liczony osobno niżej
        ride[col] = np.interp(t_ride, t_w, w[api_name].astype(float).to_numpy())

    # Kierunku nie można interpolować wprost (średnia z 350° i 10° to nie 180°),
    # więc interpolujemy składowe wektora i składamy z powrotem w kąt.
    rad = np.deg2rad(w["wind_direction_10m"].astype(float).to_numpy())
    s_i = np.interp(t_ride, t_w, np.sin(rad))
    c_i = np.interp(t_ride, t_w, np.cos(rad))
    ride["wind_dir_deg"] = np.rad2deg(np.arctan2(s_i, c_i)) % 360

    if single:  # jedna wartość na całą jazdę (średnia z czasu jazdy)
        for col in ("temp_air_c", "humidity_pct", "wind_kmh"):
            ride[col] = round(ride[col].mean(), 1)
        ride["wind_dir_deg"] = round(np.rad2deg(np.arctan2(s_i.mean(), c_i.mean())) % 360)
    return ride


def main():
    ap = argparse.ArgumentParser(description="Dodaje temperaturę powietrza z Open-Meteo")
    ap.add_argument("input", nargs="?", default="csv/all_rides_grade.csv", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--single", action="store_true",
                    help="jedna (średnia) wartość pogody na całą jazdę")
    args = ap.parse_args()

    if not args.input.exists():
        sys.exit(f"Nie ma pliku: {args.input}")
    out = args.out or args.input.with_name(args.input.stem + "_weather.csv")

    df = pd.read_csv(args.input)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, format="mixed")
    if "temperature" in df.columns:
        df = df.rename(columns={"temperature": "temp_device_c"})

    parts = []
    for ride_id, ride in df.groupby("ride_id"):
        print(f"{ride_id} ({ride['timestamp'].min():%Y-%m-%d})")
        ride = add_weather(ride, args.single)
        if "temp_air_c" in ride:
            msg = f"    powietrze {ride['temp_air_c'].mean():.1f} °C"
            if "temp_device_c" in ride:
                msg += f", zegarek {ride['temp_device_c'].mean():.1f} °C"
            print(msg)
        parts.append(ride)
        time.sleep(0.3)  # nie zasypujemy API zapytaniami

    df = pd.concat(parts, ignore_index=True)
    df.to_csv(out, index=False)
    print(f"\nZapisano {out}: {len(df)} wierszy")


if __name__ == "__main__":
    main()