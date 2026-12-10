"""
Przygotowanie danych do modelu predykcji tętna (analiza eksploracyjna, pkt 2 i 3).

Wejście:  csv/all_rides_clean_5s.csv  (wynik analiza_statystyczna.py: dane oczyszczone, krok 5 s)
Wyjście:  dane_model/dataset.npz       okna czasowe X i cele y dla zbiorów train / val / test
          dane_model/skaler.json       parametry normalizacji (do odwrócenia skalowania)
          dane_model/podzial.csv       która jazda trafiła do którego zbioru
          dane_model/podzial.png       wykres podziału danych

Użycie (Windows, w folderze ze skryptem):
    py przygotuj_dane.py
    py przygotuj_dane.py --okno 120 --horyzont 30 --norm zscore
    py przygotuj_dane.py --cechy heart_rate power_est_w speed_kmh grade_pct

Co robi:
    1. Dzieli każdą jazdę na ciągłe odcinki (postoje i przerwy w zapisie przerywają odcinek,
       żeby okno nigdy nie łączyło danych sprzed i po przerwie).
    2. Dzieli jazdy chronologicznie: ~70% pierwszych rekordów -> uczące, ~20% -> walidujące,
       ~10% ostatnich -> testowe. Granica zawsze między jazdami, nie w środku jazdy.
    3. Normalizuje cechy (min-max do [0, 1] lub z-score). Parametry liczone TYLKO na zbiorze
       uczącym, żeby informacja z walidacji/testu nie "przeciekła" do modelu.
    4. Tnie dane na okna: wejście = ostatnie `okno` sekund wszystkich cech,
       wyjście = tętno za `horyzont` sekund od końca okna.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

KROK_S = 5
DOMYSLNE_CECHY = ["heart_rate", "power_est_w", "speed_kmh", "grade_pct",
                  "temp_air_c", "elapsed_s"]
CEL = "heart_rate"

C = {"surface": "#fcfcfb", "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#898781",
     "grid": "#e1e0d9", "axis": "#c3c2b7",
     "train": "#2a78d6", "val": "#eb6834", "test": "#1baf7a"}
NAZWY = {"train": "uczący", "val": "walidujący", "test": "testowy"}


# ---------------------------------------------------------------------------

def podziel_jazdy(df: pd.DataFrame, proporcje=(0.7, 0.2, 0.1)) -> pd.Series:
    """Chronologiczny podział jazd na train/val/test wg skumulowanej liczby rekordów."""
    info = df.groupby("ride_id").agg(start=("timestamp", "min"), n=("timestamp", "size"))
    info = info.sort_values("start")
    udzial = info["n"].cumsum() / info["n"].sum()
    granica_train, granica_val = proporcje[0], proporcje[0] + proporcje[1]
    # jazda trafia do zbioru, w którym leży jej środek
    srodek = udzial - info["n"] / info["n"].sum() / 2
    zbior = np.where(srodek < granica_train, "train",
                     np.where(srodek < granica_val, "val", "test"))
    return pd.Series(zbior, index=info.index, name="zbior")


def dopasuj_skaler(train: pd.DataFrame, cechy, metoda: str) -> dict:
    sk = {"metoda": metoda, "cechy": {}}
    for c in cechy:
        s = train[c]
        if metoda == "minmax":
            lo, hi = float(s.min()), float(s.max())
            sk["cechy"][c] = {"min": lo, "max": hi}
        else:
            sk["cechy"][c] = {"mean": float(s.mean()), "std": float(s.std()) or 1.0}
    return sk


def skaluj(df: pd.DataFrame, sk: dict) -> pd.DataFrame:
    df = df.copy()
    for c, p in sk["cechy"].items():
        if sk["metoda"] == "minmax":
            df[c] = (df[c] - p["min"]) / ((p["max"] - p["min"]) or 1.0)
        else:
            df[c] = (df[c] - p["mean"]) / p["std"]
    return df


def odcinki(r: pd.DataFrame):
    """Ciągłe odcinki jazdy: przerwa > 1 krok rozpoczyna nowy odcinek."""
    przerwa = r["timestamp"].diff().dt.total_seconds().ne(KROK_S)
    return r.groupby(przerwa.cumsum())


def utworz_okna(df_s: pd.DataFrame, df_raw: pd.DataFrame, cechy, w: int, h: int):
    """Zwraca X (N, w, F), y (N,), y_naiwne (N,) i metadane okien."""
    X, y, y_naiwne, meta = [], [], [], []
    for ride_id, r in df_s.groupby("ride_id", sort=False):
        raw = df_raw.loc[r.index]
        for _, seg in odcinki(r):
            n = len(seg) - w - h + 1
            if n <= 0:
                continue
            a = seg[cechy].to_numpy(np.float32)
            okna = np.lib.stride_tricks.sliding_window_view(a, (w, len(cechy)))[:n, 0]
            hr_skal = seg[CEL].to_numpy(np.float32)
            hr_raw = raw.loc[seg.index, CEL].to_numpy(np.float32)
            idx_cel = np.arange(n) + w - 1 + h
            X.append(okna)
            y.append(hr_skal[idx_cel])
            # punkt odniesienia: "tętno za h kroków = tętno teraz" (w jednostkach bpm)
            y_naiwne.append(np.stack([hr_raw[np.arange(n) + w - 1], hr_raw[idx_cel]], axis=1))
            meta.append(pd.DataFrame({
                "ride_id": ride_id,
                "timestamp_cel": seg["timestamp"].to_numpy()[idx_cel],
            }))
    if not X:
        return None
    return (np.concatenate(X), np.concatenate(y), np.concatenate(y_naiwne),
            pd.concat(meta, ignore_index=True))


def metryki(pred, prawda):
    e = pred - prawda
    return {"MAE": float(np.abs(e).mean()), "RMSE": float(np.sqrt((e ** 2).mean()))}


def wykres_podzialu(info: pd.DataFrame, liczby: dict, path: Path):
    plt.rcParams.update({
        "figure.facecolor": C["surface"], "axes.facecolor": C["surface"],
        "savefig.facecolor": C["surface"], "font.size": 10, "axes.titlesize": 12,
        "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelcolor": C["ink2"], "axes.edgecolor": C["axis"],
        "xtick.color": C["muted"], "ytick.color": C["muted"],
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": C["grid"], "grid.linewidth": 0.6, "axes.axisbelow": True,
    })
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), gridspec_kw={"width_ratios": [2.4, 1]})
    ax = axes[0]
    for zb in ("train", "val", "test"):
        d = info[info["zbior"] == zb]
        ax.bar(d["start"].dt.tz_convert("Europe/Warsaw").dt.tz_localize(None), d["czas_min"],
               width=2.5, color=C[zb], label=f"{NAZWY[zb]} ({len(d)} jazd)")
    ax.set_title("Podział jazd w czasie")
    ax.set_ylabel("Czas jazdy [min]")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="x", visible=False)

    ax = axes[1]
    zb = ["train", "val", "test"]
    vals = [liczby[z] for z in zb]
    bars = ax.bar([NAZWY[z] for z in zb], vals, color=[C[z] for z in zb], width=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}".replace(",", " ") +
                f"\n{v / sum(vals):.0%}", ha="center", va="bottom", fontsize=9, color=C["ink2"])
    ax.set_title("Liczba okien")
    ax.margins(y=0.2)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Okna czasowe do modelu predykcji tętna")
    ap.add_argument("input", nargs="?", default="csv/all_rides_clean_5s.csv", type=Path)
    ap.add_argument("--out", type=Path, default=Path("dane_model"))
    ap.add_argument("--cechy", nargs="+", default=DOMYSLNE_CECHY)
    ap.add_argument("--okno", type=int, default=120, help="długość okna wejściowego [s]")
    ap.add_argument("--horyzont", type=int, default=30, help="o ile sekund do przodu [s]")
    ap.add_argument("--norm", choices=["minmax", "zscore"], default="minmax")
    a = ap.parse_args()

    if not a.input.exists():
        sys.exit(f"Nie ma pliku: {a.input}  (najpierw uruchom analiza_statystyczna.py)")
    brak = [c for c in a.cechy if c not in pd.read_csv(a.input, nrows=1).columns]
    if brak:
        sys.exit(f"Brak kolumn w danych: {brak}")
    if CEL not in a.cechy:
        a.cechy = [CEL] + a.cechy  # historia tętna zawsze jest wejściem
    w, h = a.okno // KROK_S, a.horyzont // KROK_S
    a.out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(a.input)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, format="mixed")
    df = df.sort_values(["ride_id", "timestamp"]).reset_index(drop=True)
    df[a.cechy] = df.groupby("ride_id")[a.cechy].transform(lambda s: s.ffill().bfill())
    df = df.dropna(subset=a.cechy)
    print(f"Wczytano {len(df)} wierszy, {df['ride_id'].nunique()} jazd")
    print(f"Cechy wejściowe ({len(a.cechy)}): {', '.join(a.cechy)}")
    print(f"Okno: {a.okno} s ({w} kroków), horyzont: {a.horyzont} s ({h} kroków), "
          f"normalizacja: {a.norm}\n")

    # 1. podział jazd
    zbior = podziel_jazdy(df)
    df["zbior"] = df["ride_id"].map(zbior)

    # 2. normalizacja (parametry tylko z danych uczących)
    sk = dopasuj_skaler(df[df["zbior"] == "train"], a.cechy, a.norm)
    sk.update({"cel": CEL, "okno_s": a.okno, "horyzont_s": a.horyzont, "krok_s": KROK_S,
               "kolejnosc_cech": a.cechy})
    df_s = skaluj(df, sk)

    # 3. okna
    wynik, liczby = {}, {}
    for zb in ("train", "val", "test"):
        idx = df.index[df["zbior"] == zb]
        o = utworz_okna(df_s.loc[idx], df.loc[idx], a.cechy, w, h)
        if o is None:
            sys.exit(f"Zbiór {zb} nie ma żadnych okien - za mało danych?")
        X, y, naiwne, meta = o
        wynik[f"X_{zb}"], wynik[f"y_{zb}"] = X, y
        wynik[f"hr_teraz_{zb}"], wynik[f"hr_cel_{zb}"] = naiwne[:, 0], naiwne[:, 1]
        meta.to_csv(a.out / f"okna_{zb}.csv", index=False)
        liczby[zb] = len(y)
        m = metryki(naiwne[:, 0], naiwne[:, 1])
        print(f"  {NAZWY[zb]:11s} {zbior.eq(zb).sum():3d} jazd, {len(y):7d} okien  "
              f"X{tuple(X.shape)}   punkt odniesienia: MAE {m['MAE']:.2f} bpm, "
              f"RMSE {m['RMSE']:.2f} bpm")

    np.savez_compressed(a.out / "dataset.npz", **wynik, cechy=np.array(a.cechy))
    (a.out / "skaler.json").write_text(json.dumps(sk, indent=2, ensure_ascii=False), encoding="utf-8")

    info = df.groupby("ride_id").agg(start=("timestamp", "min"), koniec=("timestamp", "max"),
                                      wiersze=("timestamp", "size"), zbior=("zbior", "first"))
    info["czas_min"] = (info["koniec"] - info["start"]).dt.total_seconds() / 60
    info = info.sort_values("start")
    info.to_csv(a.out / "podzial.csv", sep=";", decimal=",", encoding="utf-8-sig")
    wykres_podzialu(info, liczby, a.out / "podzial.png")

    print(f"\nPunkt odniesienia = \"tętno za {a.horyzont} s będzie takie jak teraz\". "
          f"Model musi mieć niższe MAE/RMSE.")
    print(f"Zapisano: {a.out / 'dataset.npz'}, skaler.json, podzial.csv, podzial.png")


if __name__ == "__main__":
    main()