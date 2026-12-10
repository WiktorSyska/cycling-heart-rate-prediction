"""
Selekcja cech do predykcji tętna (temat 4: "Selekcja cech i predykcja wielowymiarowych
szeregów czasowych z zastosowaniem sztucznych sieci neuronowych").

Trzy metody:
  1. FILTR (bez modelu): korelacja Pearsona i informacja wzajemna (mutual information)
     każdej cechy ze ZMIANĄ tętna za 30 s, liczone na danych uczących.
  2. WRAPPER (z modelem): sieć uczona na coraz większych zestawach cech dodawanych
     w kolejności z rankingu filtru. Wybieramy najmniejszy zestaw, którego błąd
     walidacji jest prawie tak dobry jak najlepszy.
  3. WAŻNOŚĆ PERMUTACYJNA: w modelu nauczonym na wszystkich cechach losowo mieszamy
     po kolei jedną cechę i mierzymy, o ile rośnie błąd. Duży wzrost = ważna cecha.

Wybór odbywa się WYŁĄCZNIE na zbiorach uczącym i walidującym. Zbiór testowy zostaje
nietknięty do końcowej oceny (przygotuj_dane.py + trenuj_model.py z wybranymi cechami).

Użycie (Windows, w folderze z pozostałymi skryptami):
    py -m pip install scikit-learn
    py selekcja_cech.py
    py selekcja_cech.py --model mlp --lr 0.0003 --batch 512
    py selekcja_cech.py --podzbior 1.0 --epoki 60     (dokładniej, ale dłużej)

Wymaga plików przygotuj_dane.py i trenuj_model.py w tym samym folderze.
Wyniki: folder selekcja/ (tabele CSV + wykresy PNG).
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import przygotuj_dane as pdn
import trenuj_model as tm

try:
    from sklearn.feature_selection import mutual_info_regression
except ImportError:
    mutual_info_regression = None

KANDYDACI = ["power_est_w", "speed_kmh", "grade_pct", "temp_air_c", "elapsed_s",
             "headwind_kmh", "crosswind_kmh", "humidity_pct", "altitude", "climb_cum_m",
             "work_cum_kj", "days_since_prev", "start_hour"]
OPISY = {
    "heart_rate": "Tętno (historia)", "power_est_w": "Szacowana moc", "speed_kmh": "Prędkość",
    "grade_pct": "Nachylenie", "temp_air_c": "Temperatura powietrza",
    "elapsed_s": "Czas od startu", "headwind_kmh": "Wiatr czołowy",
    "crosswind_kmh": "Wiatr boczny", "humidity_pct": "Wilgotność", "altitude": "Wysokość",
    "climb_cum_m": "Skumulowane przewyższenie", "work_cum_kj": "Skumulowana praca",
    "days_since_prev": "Dni od poprzedniej jazdy", "start_hour": "Godzina startu",
}
C = tm.C


class DaneMem:
    """Ten sam interfejs co trenuj_model.Dane, ale budowany w pamięci."""

    def __init__(self, okna: dict, sk: dict, cechy: list):
        self.sk, self.cechy = sk, cechy
        self.i_hr = cechy.index("heart_rate")
        p = sk["cechy"]["heart_rate"]
        self.skala, self.przes = p["max"] - p["min"], p["min"]
        for k, v in okna.items():
            setattr(self, k, v)

    def do_bpm(self, y):
        return y * self.skala + self.przes


def zbuduj_okna(df, cechy, w, h, podzbior, rng):
    sk = pdn.dopasuj_skaler(df[df["zbior"] == "train"], cechy, "minmax")
    df_s = pdn.skaluj(df, sk)
    okna = {}
    for zb in ("train", "val"):
        idx = df.index[df["zbior"] == zb]
        X, y, naiwne, _ = pdn.utworz_okna(df_s.loc[idx], df.loc[idx], cechy, w, h)
        if zb == "train" and podzbior < 1.0:   # losowy podzbiór okien uczących (szybciej)
            wyb = rng.choice(len(y), int(len(y) * podzbior), replace=False)
            X, y, naiwne = X[wyb], y[wyb], naiwne[wyb]
        okna[f"X_{zb}"], okna[f"y_{zb}"] = X, y
        okna[f"hr_teraz_{zb}"], okna[f"hr_cel_{zb}"] = naiwne[:, 0], naiwne[:, 1]
    return DaneMem(okna, sk, cechy)


# ---------------------------------------------------------------------------
# 1. Filtr
# ---------------------------------------------------------------------------

def cel_delta(df, h):
    """Zmiana tętna za h kroków (tylko gdy odcinek jest ciągły)."""
    przyszle = df.groupby("ride_id")["heart_rate"].shift(-h)
    t_przyszle = df.groupby("ride_id")["timestamp"].shift(-h)
    ciagle = (t_przyszle - df["timestamp"]).dt.total_seconds() == h * pdn.KROK_S
    return (przyszle - df["heart_rate"]).where(ciagle)


def ranking_filtr(df, kandydaci, h, rng):
    tr = df[df["zbior"] == "train"].copy()
    tr["delta"] = cel_delta(tr, h)
    tr = tr.dropna(subset=["delta"] + kandydaci)
    probka = tr.sample(min(len(tr), 20000), random_state=1)
    wiersze = []
    for c in ["heart_rate"] + kandydaci:
        r = np.corrcoef(tr[c], tr["delta"])[0, 1]
        wiersze.append({"cecha": c, "opis": OPISY.get(c, c), "r_Pearsona": r, "abs_r": abs(r)})
    rank = pd.DataFrame(wiersze)
    if mutual_info_regression is not None:
        rank["MI"] = mutual_info_regression(probka[rank["cecha"]], probka["delta"],
                                            random_state=1)
        rank["ranga"] = (rank["abs_r"].rank(ascending=False) + rank["MI"].rank(ascending=False)) / 2
    else:
        print("  (brak scikit-learn - ranking tylko wg korelacji Pearsona)")
        rank["MI"] = np.nan
        rank["ranga"] = rank["abs_r"].rank(ascending=False)
    return rank.sort_values("ranga").reset_index(drop=True)


# ---------------------------------------------------------------------------
# 3. Ważność permutacyjna
# ---------------------------------------------------------------------------

def waznosc_permutacyjna(model, dane, device, delta, powtorzenia, rng):
    bazowy = tm.metryki_bpm(tm.przewiduj(model, dane.X_val, dane, delta, device),
                            dane.hr_cel_val)["MAE"]
    wiersze = []
    for j, c in enumerate(dane.cechy):
        wzrosty = []
        for _ in range(powtorzenia):
            X = dane.X_val.copy()
            X[:, :, j] = X[rng.permutation(len(X)), :, j]   # mieszamy całą historię cechy
            mae = tm.metryki_bpm(tm.przewiduj(model, X, dane, delta, device),
                                 dane.hr_cel_val)["MAE"]
            wzrosty.append(mae - bazowy)
        wiersze.append({"cecha": c, "opis": OPISY.get(c, c),
                        "wzrost_MAE_bpm": float(np.mean(wzrosty)),
                        "odch_std": float(np.std(wzrosty))})
    return bazowy, pd.DataFrame(wiersze).sort_values("wzrost_MAE_bpm", ascending=False)


# ---------------------------------------------------------------------------
# Wykresy
# ---------------------------------------------------------------------------

def wykres_filtr(rank, path):
    r = rank[rank["cecha"] != "heart_rate"].iloc[::-1]
    n = 2 if r["MI"].notna().any() else 1
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 0.42 * len(r) + 1.2), squeeze=False)
    ax = axes[0, 0]
    kol = [C["lstm"] if v < 0 else C["mlp"] for v in r["r_Pearsona"]]
    ax.barh(r["opis"], r["r_Pearsona"], color=kol, height=0.6)
    ax.axvline(0, color=C["axis"], linewidth=1)
    ax.set_title("Korelacja ze zmianą tętna za 30 s", fontsize=11)
    ax.set_xlabel("r Pearsona (niebieski dodatni, pomarańczowy ujemny)")
    ax.grid(axis="y", visible=False)
    if n == 2:
        ax = axes[0, 1]
        ax.barh(r["opis"], r["MI"], color=C["mlp"], height=0.6)
        ax.set_title("Informacja wzajemna (MI)", fontsize=11)
        ax.set_xlabel("MI [nat]")
        ax.set_yticklabels([])
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def wykres_zestawy(zest, mae_naiwny, wybrany_k, kolor, path):
    fig, ax = plt.subplots(figsize=(11, 4.6))
    x = np.arange(len(zest))
    ax.plot(x, zest["MAE_val"], color=kolor, marker="o", markersize=7,
            markeredgecolor=C["surface"], markeredgewidth=2)
    ax.axhline(mae_naiwny, color=C["naiwny"], linestyle="--", linewidth=1.2)
    ax.text(len(zest) - 1, mae_naiwny, "punkt odniesienia", ha="right", va="bottom",
            fontsize=8.5, color=C["ink2"])
    ax.scatter([wybrany_k], [zest.loc[wybrany_k, "MAE_val"]], s=220, facecolor="none",
               edgecolor=C["ink"], linewidth=1.6, zorder=3)
    ax.annotate("wybrany zestaw", (wybrany_k, zest.loc[wybrany_k, "MAE_val"]),
                xytext=(0, -26), textcoords="offset points", ha="center", fontsize=9)
    ax.set_xticks(x, ["tylko tętno"] + ["+ " + OPISY.get(c, c).lower()
                                        for c in zest["dodana_cecha"].iloc[1:]],
                  rotation=35, ha="right")
    ax.set_ylabel("MAE walidacji [bpm]")
    ax.set_title("Błąd modelu przy dodawaniu kolejnych cech", fontsize=12)
    ax.margins(y=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def wykres_permutacja(perm, path):
    p = perm.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(p) + 1.2))
    kol = [C["lstm"] if c == "heart_rate" else C["mlp"] for c in p["cecha"]]
    ax.barh(p["opis"], p["wzrost_MAE_bpm"], xerr=p["odch_std"], color=kol, height=0.6,
            error_kw={"ecolor": C["ink2"], "elinewidth": 1})
    ax.axvline(0, color=C["axis"], linewidth=1)
    for y, v in enumerate(p["wzrost_MAE_bpm"]):
        ax.text(max(v, 0) + 0.02, y, f"{v:+.2f}", va="center", fontsize=8.5, color=C["ink2"])
    ax.set_title("Ważność permutacyjna: wzrost MAE po wymieszaniu cechy", fontsize=11)
    ax.set_xlabel("Wzrost MAE na zbiorze walidującym [bpm]")
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.15)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Selekcja cech do predykcji tętna")
    ap.add_argument("input", nargs="?", default="csv/all_rides_clean_5s.csv", type=Path)
    ap.add_argument("--out", type=Path, default=Path("selekcja"))
    ap.add_argument("--model", choices=["lstm", "mlp"], default="lstm")
    ap.add_argument("--okno", type=int, default=120)
    ap.add_argument("--horyzont", type=int, default=30)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--ukryte", type=int, default=64)
    ap.add_argument("--warstwy", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--epoki", type=int, default=40)
    ap.add_argument("--cierpliwosc", type=int, default=8)
    ap.add_argument("--podzbior", type=float, default=0.5,
                    help="jaka część okien uczących używana przy porównaniu zestawów")
    ap.add_argument("--tolerancja", type=float, default=0.01,
                    help="wybierz najmniejszy zestaw w granicach X od najlepszego (0.01 = 1%%)")
    ap.add_argument("--powtorzenia", type=int, default=3)
    a = ap.parse_args()

    if not a.input.exists():
        sys.exit(f"Nie ma pliku: {a.input}")
    a.out.mkdir(parents=True, exist_ok=True)
    tm.styl()
    rng = np.random.default_rng(42)
    w, h = a.okno // pdn.KROK_S, a.horyzont // pdn.KROK_S

    df = pd.read_csv(a.input)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, format="mixed")
    df = df.sort_values(["ride_id", "timestamp"]).reset_index(drop=True)
    kandydaci = [c for c in KANDYDACI if c in df.columns]
    kol = ["heart_rate"] + kandydaci
    df[kol] = df.groupby("ride_id")[kol].transform(lambda s: s.ffill().bfill())
    df[kol] = df[kol].fillna(df[kol].median())
    df = df.dropna(subset=["heart_rate"])
    df["zbior"] = df["ride_id"].map(pdn.podziel_jazdy(df))
    print(f"Dane: {len(df)} wierszy, kandydaci ({len(kandydaci)}): {', '.join(kandydaci)}")

    # 1. -------------------------------------------------------------------
    print("\n1. Filtr: korelacja i informacja wzajemna ze zmianą tętna za "
          f"{a.horyzont} s (dane uczące)")
    rank = ranking_filtr(df, kandydaci, h, rng)
    rank.round(4).to_csv(a.out / "1_ranking_filtr.csv", sep=";", decimal=",", index=False,
                         encoding="utf-8-sig")
    print(rank[["opis", "r_Pearsona", "MI"]].round(3).to_string(index=False))
    wykres_filtr(rank, a.out / "1_ranking_filtr.png")
    kolejnosc = [c for c in rank["cecha"] if c != "heart_rate"]

    # 2. -------------------------------------------------------------------
    print(f"\n2. Wrapper: {tm.NAZWY[a.model]} uczony na coraz większych zestawach "
          f"({a.podzbior:.0%} okien uczących, maks. {a.epoki} epok)")
    wiersze, model_pelny, dane_pelne, dev = [], None, None, None
    for k in range(len(kolejnosc) + 1):
        cechy = ["heart_rate"] + kolejnosc[:k]
        t0 = time.time()
        dane = zbuduj_okna(df, cechy, w, h, a.podzbior, rng)
        model, hist, dev = tm.ucz(a.model, dane, lr=a.lr, epoki=a.epoki, batch=a.batch,
                                  ukryte=a.ukryte, warstwy=a.warstwy, dropout=a.dropout,
                                  cierpliwosc=a.cierpliwosc, log=lambda *_: None)
        m = tm.metryki_bpm(tm.przewiduj(model, dane.X_val, dane, True, dev), dane.hr_cel_val)
        wiersze.append({"liczba_cech": len(cechy), "dodana_cecha": kolejnosc[k - 1] if k else "-",
                        "cechy": " ".join(cechy), "MAE_val": m["MAE"], "RMSE_val": m["RMSE"],
                        "R2_val": m["R2"], "epoki": len(hist)})
        print(f"  {len(cechy):2d} cech  {'+ ' + OPISY[kolejnosc[k-1]] if k else 'tylko tętno':32s}"
              f" MAE val {m['MAE']:.3f}  RMSE val {m['RMSE']:.3f}  ({time.time() - t0:.0f} s)")
        if k == len(kolejnosc):
            model_pelny, dane_pelne = model, dane
    zest = pd.DataFrame(wiersze)
    mae_naiwny = tm.metryki_bpm(dane_pelne.hr_teraz_val, dane_pelne.hr_cel_val)["MAE"]
    najlepszy = zest["MAE_val"].min()
    wybrany_k = int(zest.index[zest["MAE_val"] <= najlepszy * (1 + a.tolerancja)][0])
    zest["wybrany"] = zest.index == wybrany_k
    zest.round(4).to_csv(a.out / "2_zestawy_cech.csv", sep=";", decimal=",", index=False,
                         encoding="utf-8-sig")
    wykres_zestawy(zest, mae_naiwny, wybrany_k, C[a.model], a.out / "2_zestawy_cech.png")

    # 3. -------------------------------------------------------------------
    print(f"\n3. Ważność permutacyjna (model na wszystkich cechach, {a.powtorzenia} powtórzenia)")
    bazowy, perm = waznosc_permutacyjna(model_pelny, dane_pelne, dev, True, a.powtorzenia, rng)
    perm.round(4).to_csv(a.out / "3_waznosc_permutacyjna.csv", sep=";", decimal=",",
                         index=False, encoding="utf-8-sig")
    print(f"  MAE bez mieszania: {bazowy:.3f} bpm")
    print(perm[["opis", "wzrost_MAE_bpm"]].round(3).to_string(index=False))
    wykres_permutacja(perm, a.out / "3_waznosc_permutacyjna.png")

    # Podsumowanie ---------------------------------------------------------
    wybrane = zest.loc[wybrany_k, "cechy"].split()
    print(f"\n=== Wynik selekcji ===")
    print(f"Punkt odniesienia (walidacja): MAE {mae_naiwny:.3f} bpm")
    print(f"Najlepszy zestaw: MAE {najlepszy:.3f} bpm ({zest.loc[zest['MAE_val'].idxmin(), 'liczba_cech']} cech)")
    print(f"Wybrany zestaw (najmniejszy w granicach {a.tolerancja:.0%}): "
          f"{len(wybrane)} cech, MAE {zest.loc[wybrany_k, 'MAE_val']:.3f} bpm")
    print(f"  {', '.join(OPISY.get(c, c) for c in wybrane)}")
    print("\nKońcowa ocena na zbiorze testowym z wybranymi cechami:")
    print(f"  py przygotuj_dane.py --cechy {' '.join(wybrane)}")
    print(f"  py trenuj_model.py")
    print(f"\nTabele i wykresy zapisane w folderze '{a.out}'.")


if __name__ == "__main__":
    main()
