"""
Dodaje cechy pochodne: kierunek jazdy, wiatr czołowy, szacowaną moc,
zmęczenie w trakcie jazdy i kontekst jazdy.

Kolejność skryptów:
    py fit_to_csv.py garmin
    py add_grade.py
    py add_weather.py
    py add_features.py            -> csv/all_rides_grade_weather_features.csv

Parametry (opcjonalne):
    --mass 105      masa Ty + rower + wyposażenie [kg]
    --crr 0.010     współczynnik oporu toczenia (asfalt ~0.005, szuter ~0.010-0.015)
    --cda 0.40      powierzchnia oporu aerodynamicznego [m²] (na klamkach ~0.40)
    --hr-zone 150   próg tętna do liczenia czasu w wysokiej strefie [bpm]

Dodawane kolumny:
    heading_deg      kierunek jazdy [°], 0 = północ, 90 = wschód
    headwind_kmh     wiatr w twarz (+) / w plecy (-) na wysokości rowerzysty [km/h]
    crosswind_kmh    wiatr boczny (wartość bezwzględna) [km/h]
    power_est_w      szacowana moc [W], wygładzona w oknie 30 s
    climb_cum_m      skumulowane przewyższenie od startu [m] (z progiem 3 m, bez szumu)
    work_cum_kj      skumulowana praca od startu [kJ]
    hr_high_cum_s    skumulowany czas powyżej progu tętna [s]
    start_hour       godzina startu jazdy (czas lokalny)
    days_since_prev  dni od poprzedniej jazdy
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

G = 9.81
DRIVETRAIN_EFF = 0.97      # straty na napędzie
WIND_HEIGHT_FACTOR = 0.7   # wiatr z prognozy jest na 10 m, przy ziemi jest słabszy
HEADING_WINDOW_M = 30      # kierunek jazdy liczony na odcinku 30 m (mniej szumu GPS)
MAX_DT_S = 10              # dłuższa przerwa w zapisie = postój, nie liczymy pracy
CLIMB_THRESHOLD_M = 1      # zmiany wysokości mniejsze niż 3 m to szum, nie podjazd
POWER_WINDOW = "30s"       # moc wygładzana w oknie czasowym (zapis inteligentny = nierówne odstępy)


def bearing_deg(lat1, lon1, lat2, lon2):
    """Kurs z punktu 1 do punktu 2 (0 = północ, 90 = wschód)."""
    p1, p2 = np.deg2rad(lat1), np.deg2rad(lat2)
    dl = np.deg2rad(lon2 - lon1)
    x = np.sin(dl) * np.cos(p2)
    y = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    return np.rad2deg(np.arctan2(x, y)) % 360


def air_density(altitude_m, temp_c):
    """Gęstość powietrza z wysokości n.p.m. i temperatury [kg/m³]."""
    pressure = 101325 * (1 - 2.25577e-5 * altitude_m) ** 5.25588
    return pressure / (287.05 * (temp_c + 273.15))


def climb_with_threshold(alt: np.ndarray, th: float) -> np.ndarray:
    """Skumulowane przewyższenie z histerezą: wzrost liczy się dopiero,
    gdy wysokość urośnie o co najmniej `th` metrów od ostatniego punktu odniesienia.
    Bez tego każde drganie wysokości o +-1 m dodaje się do sumy."""
    total, ref, out = 0.0, alt[0], np.empty(len(alt))
    for i, h in enumerate(alt):
        if h - ref >= th:
            total += h - ref
            ref = h
        elif ref - h >= th:
            ref = h
        out[i] = total
    return out


def time_smooth(s: pd.Series, ts: pd.Series, window: str) -> pd.Series:
    """Średnia krocząca po czasie (a nie po liczbie wierszy)."""
    tmp = pd.Series(s.to_numpy(), index=pd.DatetimeIndex(ts))
    return pd.Series(tmp.rolling(window, min_periods=1).mean().to_numpy(), index=s.index)


def smooth(s: pd.Series, n: int = 5) -> pd.Series:
    return s.rolling(n, center=True, min_periods=1).median() \
            .rolling(n, center=True, min_periods=1).mean()


def ride_features(ride: pd.DataFrame, a) -> pd.DataFrame:
    ride = ride.sort_values("timestamp").copy()
    dt = ride["timestamp"].diff().dt.total_seconds().fillna(0)

    # --- kierunek jazdy ---------------------------------------------------
    # Porównujemy pozycję teraz z pozycją sprzed ~30 m drogi, a nie z poprzednim
    # punktem - pojedyncze punkty GPS skaczą o kilka metrów.
    dist = ride["distance"].ffill().fillna(0).cummax().to_numpy()
    lat, lon = ride["lat"].to_numpy(), ride["lon"].to_numpy()
    idx_back = np.searchsorted(dist, dist - HEADING_WINDOW_M)
    heading = bearing_deg(lat[idx_back], lon[idx_back], lat, lon)
    heading[dist - dist[idx_back] < HEADING_WINDOW_M / 2] = np.nan  # postój / start
    ride["heading_deg"] = pd.Series(heading, index=ride.index).ffill()

    # --- wiatr względem kierunku jazdy -------------------------------------
    # wind_dir_deg to kierunek, Z KTÓREGO wieje wiatr.
    # Jeśli wiatr wieje dokładnie stamtąd, dokąd jadę (różnica kątów 0°),
    # to wieje mi w twarz: cos(0) = 1 -> pełny wiatr czołowy.
    # Różnica 180° -> cos = -1 -> wiatr w plecy. 90° -> cos = 0 -> wiatr boczny.
    if {"wind_kmh", "wind_dir_deg"} <= set(ride.columns):
        wind = ride["wind_kmh"] * WIND_HEIGHT_FACTOR
        angle = np.deg2rad(ride["wind_dir_deg"] - ride["heading_deg"])
        ride["headwind_kmh"] = wind * np.cos(angle)
        ride["crosswind_kmh"] = (wind * np.sin(angle)).abs()
    else:
        ride["headwind_kmh"] = 0.0
        print("    brak kierunku wiatru (uruchom nowy add_weather.py) - przyjmuję 0")

    # --- szacowana moc ------------------------------------------------------
    # Bez członu przyspieszenia: przy zapisie inteligentnym (nierówne odstępy)
    # pochodna prędkości to głównie szum. Na tętno i tak wpływa wysiłek uśredniony.
    v = smooth(ride["speed_kmh"].fillna(0)) / 3.6                    # m/s

    theta = np.arctan(ride["grade_pct"].fillna(0) / 100)
    temp = ride["temp_air_c"] if "temp_air_c" in ride else pd.Series(15.0, index=ride.index)
    rho = air_density(ride["altitude"].ffill().fillna(200), temp.fillna(15))
    v_air = v + ride["headwind_kmh"].fillna(0) / 3.6                 # prędkość względem powietrza

    p_roll = a.mass * G * np.cos(theta) * a.crr * v
    p_grav = a.mass * G * np.sin(theta) * v
    p_aero = 0.5 * rho * a.cda * v_air * v_air.abs() * v
    power = (p_roll + p_grav + p_aero) / DRIVETRAIN_EFF
    power[v < 1] = 0                                                  # postój
    power = power.clip(0, 1000)                                       # ujemna = toczenie się bez pedałowania
    ride["power_est_w"] = time_smooth(power, ride["timestamp"], POWER_WINDOW).round(0)

    # --- zmęczenie ----------------------------------------------------------
    alt_s = smooth(ride["altitude"].ffill().bfill()).to_numpy()
    ride["climb_cum_m"] = climb_with_threshold(alt_s, CLIMB_THRESHOLD_M).round(1)
    dt_work = dt.clip(upper=MAX_DT_S)
    ride["work_cum_kj"] = (ride["power_est_w"] * dt_work).cumsum().div(1000).round(1)
    high = (ride["heart_rate"] >= a.hr_zone).astype(float)
    ride["hr_high_cum_s"] = (high * dt_work).cumsum()

    # --- kontekst -----------------------------------------------------------
    ride["start_hour"] = ride["timestamp"].iloc[0].tz_convert("Europe/Warsaw").hour
    return ride


def main():
    ap = argparse.ArgumentParser(description="Cechy pochodne jazdy")
    ap.add_argument("input", nargs="?", default="csv/all_rides_grade_weather.csv", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--mass", type=float, default=105)
    ap.add_argument("--crr", type=float, default=0.010)
    ap.add_argument("--cda", type=float, default=0.40)
    ap.add_argument("--hr-zone", type=float, default=150)
    a = ap.parse_args()

    if not a.input.exists():
        sys.exit(f"Nie ma pliku: {a.input}  (najpierw add_grade.py i add_weather.py)")
    out = a.out or a.input.with_name(a.input.stem + "_features.csv")

    df = pd.read_csv(a.input)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, format="mixed")
    if "grade_pct" not in df:
        sys.exit("Brak kolumny grade_pct - najpierw uruchom add_grade.py")

    parts = []
    for ride_id, ride in df.groupby("ride_id"):
        r = ride_features(ride, a)
        moving = r["speed_kmh"] > 3
        print(f"{ride_id}: śr. moc {r.loc[moving, 'power_est_w'].mean():.0f} W, "
              f"praca {r['work_cum_kj'].iloc[-1]:.0f} kJ, "
              f"przewyższenie {r['climb_cum_m'].iloc[-1]:.0f} m, "
              f"śr. wiatr czołowy {r['headwind_kmh'].mean():+.1f} km/h")
        parts.append(r)

    df = pd.concat(parts, ignore_index=True)

    # dni od poprzedniej jazdy (pierwsza jazda w zbiorze: brak danych)
    starts = df.groupby("ride_id")["timestamp"].min().sort_values()
    gaps = starts.diff().dt.total_seconds().div(86400).round(1)
    df["days_since_prev"] = df["ride_id"].map(gaps)

    df.to_csv(out, index=False)
    print(f"\nZapisano {out}: {len(df)} wierszy, {df.shape[1]} kolumn")


if __name__ == "__main__":
    main()