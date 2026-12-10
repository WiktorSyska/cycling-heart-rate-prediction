"""
Konwerter plików Garmin .FIT (również w ZIP-ach z "Eksportuj oryginał") do CSV.

Użycie:
    pip install garmin-fit-sdk pandas
    python fit_to_csv.py <folder_z_plikami> [--out csv] [--all]

Wynik:
    csv/<nazwa_jazdy>.csv  - osobny plik dla każdej jazdy
    csv/all_rides.csv      - wszystkie jazdy razem (kolumna ride_id)

Domyślnie brane są tylko aktywności kolarskie; --all wyłącza ten filtr.
"""

import argparse
import sys
import zipfile
from pathlib import Path

import pandas as pd
from garmin_fit_sdk import Decoder, Stream

SEMICIRCLE_TO_DEG = 180.0 / 2**31

# Kolumna wyjściowa -> pola FIT w kolejności preferencji
FIELDS = {
    "heart_rate": ["heart_rate"],
    "speed": ["enhanced_speed", "speed"],            # m/s
    "cadence": ["cadence"],
    "altitude": ["enhanced_altitude", "altitude"],   # m
    "distance": ["distance"],                        # m
    "temperature": ["temperature"],                  # °C
    "power": ["power"],                              # W (jeśli jest miernik mocy)
    "lat": ["position_lat"],
    "lon": ["position_long"],
}


def iter_fit_sources(folder: Path):
    """Zwraca (nazwa, bajty) dla każdego pliku .fit, także wewnątrz ZIP-ów."""
    for path in sorted(folder.rglob("*")):
        suffix = path.suffix.lower()
        if suffix == ".fit":
            yield path.stem, path.read_bytes()
        elif suffix == ".zip":
            with zipfile.ZipFile(path) as zf:
                for name in zf.namelist():
                    if name.lower().endswith(".fit"):
                        yield Path(name).stem, zf.read(name)


def decode(data: bytes) -> dict:
    """Dekoduje plik FIT oficjalnym SDK Garmina."""
    decoder = Decoder(Stream.from_byte_array(bytearray(data)))
    messages, errors = decoder.read(convert_datetimes_to_dates=True)
    if errors and not messages.get("record_mesgs"):
        raise ValueError(errors[0])
    return messages


def get_sport(messages: dict) -> str | None:
    for key in ("session_mesgs", "sport_mesgs"):
        for msg in messages.get(key, []):
            sport = msg.get("sport")
            if sport:
                return str(sport)
    return None


def first_present(values: dict, keys: list[str]):
    for k in keys:
        v = values.get(k)
        if v is not None:
            return v
    return None


def parse_records(messages: dict) -> pd.DataFrame:
    rows = []
    for vals in messages.get("record_mesgs", []):
        ts = vals.get("timestamp")
        if ts is None:
            continue
        row = {"timestamp": ts}
        for col, keys in FIELDS.items():
            row[col] = first_present(vals, keys)
        rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    df = df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)

    # Konwersje jednostek
    df["speed_kmh"] = pd.to_numeric(df.pop("speed"), errors="coerce") * 3.6
    for c in ("lat", "lon"):
        df[c] = pd.to_numeric(df[c], errors="coerce") * SEMICIRCLE_TO_DEG
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    df["elapsed_s"] = (df["timestamp"] - df["timestamp"].iloc[0]).dt.total_seconds()

    # Kolumny zupełnie puste (np. power bez miernika) wyrzucamy
    df = df.dropna(axis=1, how="all")

    order = ["timestamp", "elapsed_s", "heart_rate", "speed_kmh", "cadence",
             "altitude", "distance", "temperature", "power", "lat", "lon"]
    return df[[c for c in order if c in df.columns]]


def main():
    ap = argparse.ArgumentParser(description="Garmin .FIT -> CSV")
    ap.add_argument("input", type=Path, help="folder z plikami .fit/.zip")
    ap.add_argument("--out", type=Path, default=Path("csv"), help="folder wyjściowy")
    ap.add_argument("--all", action="store_true", help="nie filtruj po sporcie")
    args = ap.parse_args()

    if not args.input.is_dir():
        sys.exit(f"Nie ma folderu: {args.input}")
    args.out.mkdir(parents=True, exist_ok=True)

    combined, skipped = [], 0
    for name, data in iter_fit_sources(args.input):
        try:
            messages = decode(data)
            sport = get_sport(messages)
            if not args.all and sport != "cycling":
                print(f"  pomijam {name} (sport: {sport})")
                skipped += 1
                continue
            df = parse_records(messages)
        except Exception as e:  # uszkodzony plik, zły CRC itp.
            print(f"  BŁĄD {name}: {e}")
            skipped += 1
            continue

        if df.empty:
            print(f"  pomijam {name} (brak rekordów)")
            skipped += 1
            continue

        df.to_csv(args.out / f"{name}.csv", index=False)
        hr_pct = df["heart_rate"].notna().mean() * 100 if "heart_rate" in df else 0
        print(f"OK {name}: {len(df)} wierszy, {df['elapsed_s'].iloc[-1] / 60:.0f} min, "
              f"tętno w {hr_pct:.0f}% próbek")

        df.insert(0, "ride_id", name)
        combined.append(df)

    if not combined:
        sys.exit("Nie skonwertowano żadnej jazdy.")

    all_df = pd.concat(combined, ignore_index=True)
    all_df.to_csv(args.out / "all_rides.csv", index=False)
    print(f"\nGotowe: {len(combined)} jazd, {len(all_df)} wierszy, pominięto {skipped}. "
          f"Zbiorczy plik: {args.out / 'all_rides.csv'}")


if __name__ == "__main__":
    main()
