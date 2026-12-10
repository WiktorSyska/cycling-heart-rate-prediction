"""
Analiza statystyczna danych z jazd (wymagania projektu, część I - dane numeryczne).

Użycie (Windows, w folderze ze skryptem):
    py -m pip install pandas numpy matplotlib scipy
    py analiza_statystyczna.py
    py analiza_statystyczna.py csv/all_rides_grade_weather_features.csv --hrmax 190 --metoda srednia

Kroki:
    1. Czyszczenie danych i uzupełnianie braków   -> wyniki/1_czyszczenie.csv
    2. Statystyki opisowe                         -> wyniki/2_statystyki_opisowe.csv
    3. Korelacja Pearsona + autokorelacja tętna   -> wyniki/3_korelacje.csv, wykresy
    4. Regresja liniowa (wzory)                   -> wyniki/4_regresja.csv
    5. Wykresy                                    -> wyniki/wykresy/*.png
Dodatkowo:
    csv/all_rides_clean.csv      dane po czyszczeniu (oryginalny krok czasu)
    csv/all_rides_clean_5s.csv   dane po czyszczeniu, przepróbkowane do 5 s (do modelu)
    wyniki/0_podsumowanie_jazd.csv  jedna linijka na jazdę

Pliki CSV z wynikami mają separator ";" i przecinek dziesiętny (polski Excel).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

try:
    from scipy import stats as sps
except ImportError:  # scipy jest opcjonalne (tylko p-value)
    sps = None

# ---------------------------------------------------------------------------
# Konfiguracja
# ---------------------------------------------------------------------------

# Prawidłowe zakresy wartości: wszystko poza nimi to błąd pomiaru
ZAKRESY = {
    "heart_rate":    (40, 210),    # bpm
    "speed_kmh":     (0, 80),      # km/h
    "altitude":      (-50, 2500),  # m n.p.m.
    "distance":      (0, 400_000), # m
    "grade_pct":     (-25, 25),    # %
    "temp_air_c":    (-30, 45),    # °C
    "temp_device_c": (-20, 60),    # °C
    "humidity_pct":  (0, 100),     # %
    "wind_kmh":      (0, 120),     # km/h
    "headwind_kmh":  (-90, 90),    # km/h
    "crosswind_kmh": (0, 90),      # km/h
    "power_est_w":   (0, 1000),    # W
}

# Opisy zmiennych do tabel i wykresów
OPISY = {
    "heart_rate": "Tętno [bpm]",
    "speed_kmh": "Prędkość [km/h]",
    "altitude": "Wysokość [m n.p.m.]",
    "distance": "Dystans [m]",
    "grade_pct": "Nachylenie [%]",
    "temp_air_c": "Temperatura powietrza [°C]",
    "temp_device_c": "Temperatura z zegarka [°C]",
    "humidity_pct": "Wilgotność [%]",
    "wind_kmh": "Prędkość wiatru [km/h]",
    "headwind_kmh": "Wiatr czołowy [km/h]",
    "crosswind_kmh": "Wiatr boczny [km/h]",
    "power_est_w": "Szacowana moc [W]",
    "climb_cum_m": "Skumulowane przewyższenie [m]",
    "work_cum_kj": "Skumulowana praca [kJ]",
    "hr_high_cum_s": "Czas w wysokim tętnie [s]",
    "elapsed_s": "Czas od startu [s]",
    "start_hour": "Godzina startu",
    "days_since_prev": "Dni od poprzedniej jazdy",
}

MIN_PREDKOSC_KMH = 3      # wolniej = postój, wiersz usuwany
MIN_POKRYCIE_HR = 0.80    # jazdy z tętnem w < 80% próbek są odrzucane
SKOK_HR_BPM = 30          # odchylenie od mediany kroczącej > 30 bpm = błąd czujnika
KROK = "5s"               # krok przepróbkowania

# Kolory (paleta referencyjna, tryb jasny)
C = {
    "surface": "#fcfcfb", "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#898781",
    "grid": "#e1e0d9", "axis": "#c3c2b7",
    "s1": "#2a78d6", "s2": "#eb6834", "s3": "#1baf7a", "s4": "#eda100",
}
SEKWENCJA_NIEBIESKA = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]
DIVERGING = LinearSegmentedColormap.from_list(
    "niebieski_czerwony", ["#1c5cab", "#86b6ef", "#f0efec", "#ec8a8a", "#c03636"])


def styl_wykresow():
    plt.rcParams.update({
        "figure.facecolor": C["surface"], "axes.facecolor": C["surface"],
        "savefig.facecolor": C["surface"], "figure.dpi": 110, "savefig.dpi": 150,
        "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.labelcolor": C["ink2"],
        "text.color": C["ink"], "axes.edgecolor": C["axis"],
        "xtick.color": C["muted"], "ytick.color": C["muted"],
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": C["grid"], "grid.linewidth": 0.6,
        "axes.axisbelow": True, "lines.linewidth": 2, "legend.frameon": False,
    })


def zapisz_csv(df: pd.DataFrame, path: Path, index=False):
    df.to_csv(path, sep=";", decimal=",", index=index, encoding="utf-8-sig")


def opis(col):
    return OPISY.get(col, col)


# ---------------------------------------------------------------------------
# 1. Czyszczenie danych
# ---------------------------------------------------------------------------

def wykryj_bledy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Wykrywa błędne wartości i zamienia je na NaN. Zwraca dane i raport."""
    df = df.copy()
    raport = []
    for col, (lo, hi) in ZAKRESY.items():
        if col not in df:
            continue
        braki = int(df[col].isna().sum())
        poza = (df[col] < lo) | (df[col] > hi)
        df.loc[poza, col] = np.nan
        skoki = 0
        if col == "heart_rate":
            # nagłe skoki tętna (typowy błąd pasa / optycznego czujnika)
            med = df.groupby("ride_id")[col].transform(
                lambda s: s.rolling(15, center=True, min_periods=3).median())
            skok = (df[col] - med).abs() > SKOK_HR_BPM
            skoki = int(skok.sum())
            df.loc[skok, col] = np.nan
        raport.append({"zmienna": col, "zakres_poprawny": f"{lo} – {hi}",
                       "braki": braki, "poza_zakresem": int(poza.sum()),
                       "skoki": skoki})
    return df, pd.DataFrame(raport)


def uzupelnij_braki(df: pd.DataFrame, kolumny, metoda: str, rng) -> pd.DataFrame:
    """Uzupełnia braki (NaN) w obrębie każdej jazdy.
    metoda:
        interp  - interpolacja liniowa w czasie (najlepsza dla szeregów czasowych)
        srednia - średnia wartość zmiennej w danej jeździe
        losowa  - losowa wartość z zakresu [kwantyl 0.1, kwantyl 0.9] danej zmiennej
    """
    df = df.copy()
    for col in kolumny:
        if col not in df or not df[col].isna().any():
            continue
        if metoda == "interp":
            df[col] = df.groupby("ride_id", group_keys=False)[col].apply(
                lambda s: s.interpolate(limit_direction="both"))
        elif metoda == "srednia":
            df[col] = df[col].fillna(df.groupby("ride_id")[col].transform("mean"))
        elif metoda == "losowa":
            q10, q90 = df[col].quantile([0.1, 0.9])
            n = df[col].isna().sum()
            df.loc[df[col].isna(), col] = rng.uniform(q10, q90, n)
        # jazda, w której zmienna jest w całości pusta -> średnia globalna
        df[col] = df[col].fillna(df[col].mean())
    return df


def czyszczenie(df: pd.DataFrame, metoda: str, rng) -> tuple[pd.DataFrame, pd.DataFrame]:
    n0, jazdy0 = len(df), df["ride_id"].nunique()

    # jazdy z zbyt słabym pokryciem tętnem
    pokrycie = df.groupby("ride_id")["heart_rate"].apply(
        lambda s: s.between(*ZAKRESY["heart_rate"]).mean())
    zle_jazdy = pokrycie[pokrycie < MIN_POKRYCIE_HR].index
    df = df[~df["ride_id"].isin(zle_jazdy)]

    df, raport = wykryj_bledy(df)

    # postoje
    postoj = df["speed_kmh"].fillna(0) < MIN_PREDKOSC_KMH
    df = df[~postoj].copy()

    kolumny = [c for c in ZAKRESY if c in df] + \
              [c for c in ("days_since_prev",) if c in df]
    df = uzupelnij_braki(df, kolumny, metoda, rng)
    raport["uzupelniono_metoda"] = metoda

    print(f"  odrzucone jazdy (tętno < {MIN_POKRYCIE_HR:.0%} próbek): {len(zle_jazdy)}"
          + (f" -> {', '.join(map(str, zle_jazdy))}" if len(zle_jazdy) else ""))
    print(f"  usunięte wiersze postoju (< {MIN_PREDKOSC_KMH} km/h): {int(postoj.sum())}")
    print(f"  wiersze: {n0} -> {len(df)}, jazdy: {jazdy0} -> {df['ride_id'].nunique()}")
    for r in raport.itertuples():
        bledy = r.braki + r.poza_zakresem + r.skoki
        if bledy:
            print(f"    {r.zmienna:15s} braki {r.braki:6d}, poza zakresem {r.poza_zakresem:6d}"
                  + (f", skoki {r.skoki:5d}" if r.skoki else ""))
    return df, raport


def przeprobkuj(df: pd.DataFrame, krok: str = KROK) -> pd.DataFrame:
    """Zapis inteligentny = nierówne odstępy. Sprowadzamy do stałego kroku."""
    num = df.select_dtypes("number").columns
    czesci = []
    for ride_id, r in df.groupby("ride_id"):
        r = r.set_index("timestamp")[num].resample(krok).mean()
        r = r.interpolate(limit=6)          # luki do 30 s uzupełniamy
        r = r.dropna(subset=["heart_rate"])  # dłuższe przerwy (postoje) zostają puste
        r.insert(0, "ride_id", ride_id)
        czesci.append(r.reset_index())
    return pd.concat(czesci, ignore_index=True)


# ---------------------------------------------------------------------------
# 2. Statystyki opisowe
# ---------------------------------------------------------------------------

def statystyki_opisowe(df: pd.DataFrame, kolumny) -> pd.DataFrame:
    wiersze = []
    for col in kolumny:
        s = df[col].dropna()
        wiersze.append({
            "zmienna": opis(col), "n": len(s),
            "min": s.min(), "max": s.max(),
            "srednia": s.mean(), "odch_std": s.std(), "mediana": s.median(),
            "Q1": s.quantile(0.25), "Q3": s.quantile(0.75),
            "kwantyl_0.1": s.quantile(0.1), "kwantyl_0.9": s.quantile(0.9),
        })
    return pd.DataFrame(wiersze).round(2)


def podsumowanie_jazd(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("ride_id")
    out = pd.DataFrame({
        "data": g["timestamp"].min().dt.tz_convert("Europe/Warsaw").dt.strftime("%Y-%m-%d %H:%M"),
        "czas_min": (g["timestamp"].max() - g["timestamp"].min()).dt.total_seconds() / 60,
        "dystans_km": (g["distance"].max() - g["distance"].min()) / 1000,
        "sr_predkosc_kmh": g["speed_kmh"].mean(),
        "sr_tetno": g["heart_rate"].mean(),
        "max_tetno": g["heart_rate"].max(),
    })
    if "climb_cum_m" in df:
        out["przewyzszenie_m"] = g["climb_cum_m"].max()
    if "power_est_w" in df:
        out["sr_moc_w"] = g["power_est_w"].mean()
    if "temp_air_c" in df:
        out["sr_temp_c"] = g["temp_air_c"].mean()
    return out.round(1).sort_values("data")


# ---------------------------------------------------------------------------
# 3. Korelacje
# ---------------------------------------------------------------------------

def pearson(x: pd.Series, y: pd.Series):
    m = x.notna() & y.notna()
    x, y = x[m], y[m]
    if sps is not None:
        r, p = sps.pearsonr(x, y)
    else:
        r, p = np.corrcoef(x, y)[0, 1], np.nan
    return float(r), float(p), int(m.sum())


def korelacje_z_tetnem(df, kolumny) -> pd.DataFrame:
    wiersze = []
    for col in kolumny:
        if col == "heart_rate":
            continue
        r, p, n = pearson(df[col], df["heart_rate"])
        sila = ("bardzo słaba" if abs(r) < 0.2 else "słaba" if abs(r) < 0.4 else
                "umiarkowana" if abs(r) < 0.6 else "silna" if abs(r) < 0.8 else "bardzo silna")
        wiersze.append({"zmienna": opis(col), "r_Pearsona": round(r, 3),
                        "p_value": p, "n": n, "sila_zwiazku": sila,
                        "kierunek": "dodatni" if r > 0 else "ujemny"})
    return pd.DataFrame(wiersze).sort_values("r_Pearsona", key=abs, ascending=False)


def autokorelacja(df5: pd.DataFrame, col: str, max_lag: int) -> np.ndarray:
    """Średnia autokorelacja zmiennej po wszystkich jazdach (krok 5 s)."""
    wyniki = []
    for _, r in df5.groupby("ride_id"):
        s = r[col].to_numpy()
        if len(s) < max_lag * 3:
            continue
        s = s - s.mean()
        den = (s ** 2).sum()
        wyniki.append([1.0] + [(s[:-k] * s[k:]).sum() / den for k in range(1, max_lag + 1)])
    return np.nanmean(wyniki, axis=0)


def korelacja_opozniona(df5: pd.DataFrame, x: str, y: str, max_lag: int) -> np.ndarray:
    """r Pearsona między x(t) a y(t + k), k = 0..max_lag kroków."""
    out = []
    for k in range(max_lag + 1):
        xs, ys = [], []
        for _, r in df5.groupby("ride_id"):
            if len(r) > k:
                xs.append(r[x].to_numpy()[: len(r) - k])
                ys.append(r[y].to_numpy()[k:])
        xs, ys = np.concatenate(xs), np.concatenate(ys)
        m = ~np.isnan(xs) & ~np.isnan(ys)
        out.append(np.corrcoef(xs[m], ys[m])[0, 1])
    return np.array(out)


# ---------------------------------------------------------------------------
# 4. Regresja liniowa
# ---------------------------------------------------------------------------

def regresja(df, x, y):
    m = df[x].notna() & df[y].notna()
    a, b = np.polyfit(df.loc[m, x], df.loc[m, y], 1)
    pred = a * df.loc[m, x] + b
    ss_res = ((df.loc[m, y] - pred) ** 2).sum()
    ss_tot = ((df.loc[m, y] - df.loc[m, y].mean()) ** 2).sum()
    r2 = 1 - ss_res / ss_tot
    znak = "+" if b >= 0 else "−"
    wzor = f"{opis(y).split(' [')[0]} = {a:.3f} · {opis(x).split(' [')[0]} {znak} {abs(b):.2f}"
    return {"x": opis(x), "y": opis(y), "a": a, "b": b, "R2": r2, "n": int(m.sum()), "wzor": wzor}


# ---------------------------------------------------------------------------
# 5. Wykresy
# ---------------------------------------------------------------------------

def kategoria_terenu(g):
    return pd.cut(g, [-np.inf, -2, 2, 6, np.inf],
                  labels=["zjazd\n(< −2%)", "płasko\n(−2…2%)", "podjazd\n(2…6%)", "stromo\n(> 6%)"])


def strefy_tetna(hr, hrmax):
    granice = [0, 0.6, 0.7, 0.8, 0.9, 10]
    etykiety = ["Z1\n< 60%", "Z2\n60–70%", "Z3\n70–80%", "Z4\n80–90%", "Z5\n> 90%"]
    return pd.cut(hr / hrmax, granice, labels=etykiety)


def zapisz(fig, folder, nazwa):
    fig.tight_layout()
    fig.savefig(folder / nazwa, bbox_inches="tight")
    plt.close(fig)
    print(f"    {nazwa}")


def wykres_strefy(df5, hrmax, folder):
    strefy = strefy_tetna(df5["heart_rate"], hrmax)
    udzial = strefy.value_counts(sort=False)
    minuty = udzial * 5 / 60
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(udzial.index.astype(str), minuty, color=SEKWENCJA_NIEBIESKA, width=0.65)
    for b, m, p in zip(bars, minuty, udzial / udzial.sum()):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{m:.0f} min\n{p:.0%}",
                ha="center", va="bottom", fontsize=9, color=C["ink2"])
    ax.set_title(f"Czas w strefach tętna (HRmax = {hrmax:.0f} bpm)")
    ax.set_ylabel("Czas [min]")
    ax.margins(y=0.18)
    ax.grid(axis="x", visible=False)
    zapisz(fig, folder, "5a_slupkowy_strefy_tetna.png")


def wykres_teren_kolowy(df5, folder):
    kat = kategoria_terenu(df5["grade_pct"]).value_counts(sort=False)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.pie(kat, labels=[k.replace("\n", " ") for k in kat.index.astype(str)],
           colors=[C["s1"], C["s3"], C["s4"], C["s2"]], autopct="%1.0f%%", startangle=90,
           counterclock=False, wedgeprops={"edgecolor": C["surface"], "linewidth": 2},
           textprops={"color": C["ink"]}, pctdistance=0.72)
    ax.set_title("Udział czasu jazdy wg rodzaju terenu")
    ax.axis("equal")
    zapisz(fig, folder, "5b_kolowy_teren.png")


def wykres_jazdy_miesiace(df, folder):
    starty = df.groupby("ride_id")["timestamp"].min().dt.tz_convert("Europe/Warsaw")
    mies = starty.dt.tz_localize(None).dt.to_period("M").value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.bar(mies.index.strftime("%Y-%m"), mies.values, color=C["s1"], width=0.65)
    for i, v in enumerate(mies.values):
        ax.text(i, v, str(v), ha="center", va="bottom", fontsize=9, color=C["ink2"])
    ax.set_title("Liczba jazd w poszczególnych miesiącach")
    ax.set_ylabel("Liczba jazd")
    ax.grid(axis="x", visible=False)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    zapisz(fig, folder, "5c_slupkowy_jazdy_miesiace.png")


def wykres_szereg_czasowy(df5, folder):
    # jazda z największym przewyższeniem - najciekawsza do pokazania
    kol = "climb_cum_m" if "climb_cum_m" in df5 else "altitude"
    rid = df5.groupby("ride_id")[kol].max().idxmax()
    r = df5[df5["ride_id"] == rid]
    # postoje są usunięte - wstawiamy pusty krok, żeby linia nie łączyła przerw
    r = r.set_index("timestamp").asfreq(KROK).reset_index()
    t = (r["timestamp"] - r["timestamp"].iloc[0]).dt.total_seconds() / 60
    panele = [("heart_rate", C["s2"]), ("altitude", C["muted"])]
    if "power_est_w" in r:
        panele.append(("power_est_w", C["s1"]))
    fig, axes = plt.subplots(len(panele), 1, figsize=(10, 2.4 * len(panele)), sharex=True)
    for ax, (col, kolor) in zip(axes, panele):
        if col == "altitude":
            ax.fill_between(t, r[col], r[col].min() - 5, color=C["grid"], linewidth=0)
        ax.plot(t, r[col], color=kolor, linewidth=1.4)
        ax.set_ylabel(opis(col), fontsize=9)
    axes[0].set_title(f"Przebieg jazdy {rid} ({r['timestamp'].iloc[0]:%Y-%m-%d})")
    axes[-1].set_xlabel("Czas od startu [min]")
    zapisz(fig, folder, "5d_szereg_czasowy_jazda.png")


def wykres_histogramy(df, kolumny, folder):
    n = len(kolumny)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3.2 * rows))
    for ax, col in zip(axes.flat, kolumny):
        s = df[col].dropna()
        ax.hist(s, bins=40, color=C["s1"], edgecolor=C["surface"], linewidth=0.5)
        ax.axvline(s.mean(), color=C["ink"], linewidth=1.2, linestyle="--")
        ax.set_title(opis(col), fontsize=10)
        ax.text(0.98, 0.95, f"śr. {s.mean():.1f}\nσ {s.std():.1f}", transform=ax.transAxes,
                ha="right", va="top", fontsize=8, color=C["ink2"])
        ax.grid(axis="x", visible=False)
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    fig.suptitle("Histogramy zmiennych (linia przerywana = średnia)", x=0.01, ha="left",
                 fontweight="bold", fontsize=12)
    zapisz(fig, folder, "5e_histogramy.png")


def _grupy(df, y, kat):
    grupy = [(str(k), df.loc[kat == k, y].dropna().to_numpy()) for k in kat.cat.categories]
    return [(k, v) for k, v in grupy if len(v) > 10]


def wykres_pudelkowe(df, folder):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    ax = axes[0]
    grupy = _grupy(df, "heart_rate", kategoria_terenu(df["grade_pct"]))
    bp = ax.boxplot([g for _, g in grupy], tick_labels=[k for k, _ in grupy], patch_artist=True,
                    widths=0.5, showfliers=False, medianprops={"color": C["ink"], "linewidth": 1.5})
    for p in bp["boxes"]:
        p.set(facecolor="#b7d3f6", edgecolor=C["s1"])
    ax.set_title("Tętno wg rodzaju terenu")
    ax.set_ylabel(opis("heart_rate"))
    ax.grid(axis="x", visible=False)

    ax = axes[1]
    if "temp_air_c" in df:
        kat = pd.cut(df["temp_air_c"], [-np.inf, 10, 15, 20, 25, np.inf],
                     labels=["< 10°C", "10–15°C", "15–20°C", "20–25°C", "> 25°C"])
        grupy = _grupy(df, "heart_rate", kat)
        bp = ax.boxplot([g for _, g in grupy], tick_labels=[k for k, _ in grupy],
                        patch_artist=True, widths=0.5, showfliers=False,
                        medianprops={"color": C["ink"], "linewidth": 1.5})
        for p in bp["boxes"]:
            p.set(facecolor="#f8c9b5", edgecolor=C["s2"])
        ax.set_title("Tętno wg temperatury powietrza")
        ax.set_ylabel(opis("heart_rate"))
        ax.grid(axis="x", visible=False)
    else:
        ax.set_visible(False)
    zapisz(fig, folder, "5f_pudelkowe.png")


def wykres_wiolinowe(df, folder):
    kat = kategoria_terenu(df["grade_pct"])
    zmienne = ["heart_rate", "speed_kmh"] + (["power_est_w"] if "power_est_w" in df else [])
    fig, axes = plt.subplots(1, len(zmienne), figsize=(5 * len(zmienne), 4.5))
    for ax, y, kolor in zip(axes, zmienne, [C["s2"], C["s3"], C["s1"]]):
        grupy = _grupy(df, y, kat)
        vp = ax.violinplot([g for _, g in grupy], showmedians=True, showextrema=False, widths=0.8)
        for b in vp["bodies"]:
            b.set(facecolor=kolor, edgecolor=kolor, alpha=0.45)
        vp["cmedians"].set(color=C["ink"], linewidth=1.5)
        ax.set_xticks(range(1, len(grupy) + 1), [k for k, _ in grupy])
        ax.set_title(opis(y).split(" [")[0] + " wg terenu")
        ax.set_ylabel(opis(y))
        ax.grid(axis="x", visible=False)
    zapisz(fig, folder, "5g_wiolinowe.png")


def wykres_rozrzutu(df, regresje, folder, rng):
    n = len(regresje)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4.5))
    axes = np.atleast_1d(axes)
    for ax, (x, y, wynik) in zip(axes, regresje):
        d = df[[x, y]].dropna()
        if len(d) > 6000:
            d = d.sample(6000, random_state=1)
        ax.scatter(d[x], d[y], s=8, color=C["s1"], alpha=0.15, linewidths=0)
        xs = np.linspace(d[x].quantile(0.005), d[x].quantile(0.995), 50)
        ax.plot(xs, wynik["a"] * xs + wynik["b"], color=C["s2"], linewidth=2.2)
        ax.set_xlabel(opis(x))
        ax.set_ylabel(opis(y))
        ax.set_title(f"{opis(y).split(' [')[0]} a {opis(x).split(' [')[0].lower()}", fontsize=11)
        ax.text(0.02, 0.97, f"y = {wynik['a']:.3f}x {'+' if wynik['b'] >= 0 else '−'} "
                f"{abs(wynik['b']):.1f}\nR² = {wynik['R2']:.3f}", transform=ax.transAxes,
                va="top", fontsize=9, color=C["ink"],
                bbox={"facecolor": C["surface"], "edgecolor": C["grid"], "boxstyle": "round"})
    zapisz(fig, folder, "5h_rozrzut_regresja.png")


def wykres_macierz_korelacji(df, kolumny, folder):
    m = df[kolumny].corr(method="pearson")
    etyk = [opis(c).split(" [")[0] for c in kolumny]
    fig, ax = plt.subplots(figsize=(1.0 + 0.62 * len(kolumny), 0.6 + 0.55 * len(kolumny)))
    im = ax.imshow(m, cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(kolumny)), etyk, rotation=45, ha="right")
    ax.set_yticks(range(len(kolumny)), etyk)
    ax.grid(False)
    for i in range(len(kolumny)):
        for j in range(len(kolumny)):
            v = m.iloc[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                    color="#ffffff" if abs(v) > 0.6 else C["ink"])
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.outline.set_visible(False)
    cb.set_label("r Pearsona")
    ax.set_title("Macierz korelacji Pearsona")
    zapisz(fig, folder, "3a_macierz_korelacji.png")


def wykres_autokorelacja(acf, xcorr, folder):
    krok_s = pd.Timedelta(KROK).total_seconds()
    fig, axes = plt.subplots(1, 2 if xcorr is not None else 1, figsize=(12, 4))
    axes = np.atleast_1d(axes)
    lag = np.arange(len(acf)) * krok_s
    axes[0].plot(lag, acf, color=C["s2"])
    axes[0].axhline(0, color=C["axis"], linewidth=1)
    axes[0].set_title("Autokorelacja tętna (średnia z jazd)")
    axes[0].set_xlabel("Przesunięcie [s]")
    axes[0].set_ylabel("Współczynnik autokorelacji")
    if xcorr is not None:
        lag2 = np.arange(len(xcorr)) * krok_s
        k = int(np.nanargmax(xcorr))
        axes[1].plot(lag2, xcorr, color=C["s1"])
        axes[1].scatter([lag2[k]], [xcorr[k]], s=60, color=C["s1"], zorder=3,
                        edgecolor=C["surface"], linewidth=2)
        axes[1].annotate(f"maksimum: {lag2[k]:.0f} s (r = {xcorr[k]:.2f})", (lag2[k], xcorr[k]),
                         xytext=(10, -18), textcoords="offset points", fontsize=9, color=C["ink"])
        axes[1].set_title("Korelacja mocy z tętnem przesuniętym w czasie")
        axes[1].set_xlabel("Tętno po upływie k sekund [s]")
        axes[1].set_ylabel("r Pearsona")
    zapisz(fig, folder, "3b_autokorelacja_tetna.png")
    return None if xcorr is None else (np.arange(len(xcorr)) * krok_s)[int(np.nanargmax(xcorr))]


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Analiza statystyczna danych z jazd")
    ap.add_argument("input", nargs="?", default="csv/all_rides_grade_weather_features.csv", type=Path)
    ap.add_argument("--out", type=Path, default=Path("wyniki"))
    ap.add_argument("--metoda", choices=["interp", "srednia", "losowa"], default="interp",
                    help="uzupełnianie braków (domyślnie interpolacja)")
    ap.add_argument("--hrmax", type=float, default=None,
                    help="tętno maksymalne do stref (domyślnie: kwantyl 0.995 z danych)")
    a = ap.parse_args()

    if not a.input.exists():
        sys.exit(f"Nie ma pliku: {a.input}")
    wykresy = a.out / "wykresy"
    wykresy.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    styl_wykresow()

    df = pd.read_csv(a.input, low_memory=False)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, format="mixed")
    df = df.sort_values(["ride_id", "timestamp"]).reset_index(drop=True)
    print(f"Wczytano {a.input}: {len(df)} wierszy, {df['ride_id'].nunique()} jazd\n")

    # 1. ------------------------------------------------------------------
    print("1. Czyszczenie danych")
    df, raport = czyszczenie(df, a.metoda, rng)
    zapisz_csv(raport, a.out / "1_czyszczenie.csv")
    df.to_csv(a.input.parent / "all_rides_clean.csv", index=False)
    df5 = przeprobkuj(df)
    df5.to_csv(a.input.parent / "all_rides_clean_5s.csv", index=False)
    print(f"  po przepróbkowaniu do {KROK}: {len(df5)} wierszy "
          f"-> {a.input.parent / 'all_rides_clean_5s.csv'}")
    zapisz_csv(podsumowanie_jazd(df), a.out / "0_podsumowanie_jazd.csv", index=True)

    # Zmienne do analizy (bez współrzędnych i kątów - średnia z kątów nie ma sensu)
    analiza = [c for c in ["heart_rate", "speed_kmh", "grade_pct", "power_est_w", "altitude",
                           "temp_air_c", "temp_device_c", "humidity_pct", "wind_kmh",
                           "headwind_kmh", "crosswind_kmh", "climb_cum_m", "work_cum_kj",
                           "elapsed_s", "start_hour", "days_since_prev"] if c in df5]

    # 2. ------------------------------------------------------------------
    print("\n2. Statystyki opisowe (dane co 5 s)")
    st = statystyki_opisowe(df5, analiza)
    zapisz_csv(st, a.out / "2_statystyki_opisowe.csv")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(st.to_string(index=False))

    # 3. ------------------------------------------------------------------
    print("\n3. Korelacja Pearsona z tętnem")
    kor = korelacje_z_tetnem(df5, analiza)
    zapisz_csv(kor, a.out / "3_korelacje.csv")
    print(kor[["zmienna", "r_Pearsona", "sila_zwiazku"]].to_string(index=False))
    wykres_macierz_korelacji(df5, analiza, wykresy)
    max_lag = int(300 / pd.Timedelta(KROK).total_seconds())
    acf = autokorelacja(df5, "heart_rate", max_lag)
    xcorr = (korelacja_opozniona(df5, "power_est_w", "heart_rate", int(120 / 5))
             if "power_est_w" in df5 else None)
    opoznienie = wykres_autokorelacja(acf, xcorr, wykresy)
    if opoznienie is not None:
        print(f"  tętno najsilniej koreluje z mocą sprzed {opoznienie:.0f} s")
    print(f"  autokorelacja tętna: po 30 s = {acf[6]:.2f}, po 60 s = {acf[12]:.2f}, "
          f"po 120 s = {acf[24]:.2f}")

    # 4. ------------------------------------------------------------------
    print("\n4. Regresja liniowa")
    pary = [(x, "heart_rate") for x in ("power_est_w", "grade_pct", "temp_air_c") if x in df5]
    if {"temp_device_c", "temp_air_c"} <= set(df5.columns):
        pary.append(("temp_air_c", "temp_device_c"))
    reg = [(x, y, regresja(df5, x, y)) for x, y in pary]
    reg_df = pd.DataFrame([w for _, _, w in reg]).round(4)
    zapisz_csv(reg_df, a.out / "4_regresja.csv")
    for _, _, w in reg:
        print(f"  {w['wzor']}   (R² = {w['R2']:.3f})")

    # 5. ------------------------------------------------------------------
    print("\n5. Wykresy")
    hrmax = a.hrmax or df5["heart_rate"].quantile(0.995)
    wykres_strefy(df5, hrmax, wykresy)
    wykres_teren_kolowy(df5, wykresy)
    wykres_jazdy_miesiace(df, wykresy)
    wykres_szereg_czasowy(df5, wykresy)
    hist = [c for c in ["heart_rate", "speed_kmh", "grade_pct", "power_est_w", "temp_air_c",
                        "headwind_kmh", "altitude", "humidity_pct", "wind_kmh"] if c in df5]
    wykres_histogramy(df5, hist, wykresy)
    wykres_pudelkowe(df5, wykresy)
    wykres_wiolinowe(df5, wykresy)
    wykres_rozrzutu(df5, reg, wykresy, rng)

    print(f"\nGotowe. Tabele w folderze '{a.out}', wykresy w '{wykresy}'.")


if __name__ == "__main__":
    main()