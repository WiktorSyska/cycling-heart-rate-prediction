"""
Aplikacja Streamlit: predykcja tętna z danych z jazd na rowerze.

Uruchomienie (Windows, w folderze z pozostałymi skryptami):
    py -m pip install streamlit
    py -m streamlit run app.py

Wymaga w tym samym folderze: przygotuj_dane.py, trenuj_model.py
oraz danych csv/all_rides_clean_5s.csv (z analiza_statystyczna.py).

Zakładki:
    Dane        wybór cech, okna i horyzontu, normalizacja, podział 70/20/10
    Uczenie     parametry uczenia, wykres błędu odświeżany w każdej epoce
    Testowanie  metryki na zbiorze testowym, przebieg tętna, błędy, porównanie modeli
    Analizy     wykresy z analizy statystycznej i selekcji cech (jeśli są)
"""

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import przygotuj_dane as pdn
import trenuj_model as tm

st.set_page_config(page_title="Predykcja tętna", page_icon="🚴", layout="wide")
tm.styl()
C = tm.C

OPISY = {
    "heart_rate": "Tętno", "power_est_w": "Szacowana moc", "speed_kmh": "Prędkość",
    "grade_pct": "Nachylenie", "temp_air_c": "Temperatura powietrza",
    "elapsed_s": "Czas od startu", "headwind_kmh": "Wiatr czołowy",
    "crosswind_kmh": "Wiatr boczny", "humidity_pct": "Wilgotność", "altitude": "Wysokość",
    "climb_cum_m": "Skumulowane przewyższenie", "work_cum_kj": "Skumulowana praca",
    "days_since_prev": "Dni od poprzedniej jazdy", "start_hour": "Godzina startu",
    "wind_kmh": "Prędkość wiatru",
}
POMIN = {"ride_id", "timestamp", "lat", "lon", "distance", "heading_deg", "wind_dir_deg",
         "hr_high_cum_s", "temp_device_c"}
DOMYSLNE = ["heart_rate", "power_est_w", "speed_kmh", "grade_pct", "temp_air_c", "elapsed_s"]
FOLDER_APP = Path("dane_app")

if "modele" not in st.session_state:
    st.session_state.modele = {}      # nazwa -> dict(model, hist, device, delta, cfg)
if "folder_danych" not in st.session_state:
    st.session_state.folder_danych = Path("dane_model")


# ---------------------------------------------------------------------------
# Dane
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def wczytaj_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, format="mixed")
    return df.sort_values(["ride_id", "timestamp"]).reset_index(drop=True)


def przygotuj(df: pd.DataFrame, cechy, okno, horyzont, norm, out: Path) -> dict:
    """To samo co przygotuj_dane.py, wywoływane z aplikacji."""
    out.mkdir(parents=True, exist_ok=True)
    w, h = okno // pdn.KROK_S, horyzont // pdn.KROK_S
    df = df.copy()
    df[cechy] = df.groupby("ride_id")[cechy].transform(lambda s: s.ffill().bfill())
    df = df.dropna(subset=cechy)
    zbior = pdn.podziel_jazdy(df)
    df["zbior"] = df["ride_id"].map(zbior)
    sk = pdn.dopasuj_skaler(df[df["zbior"] == "train"], cechy, norm)
    sk.update({"cel": "heart_rate", "okno_s": okno, "horyzont_s": horyzont,
               "krok_s": pdn.KROK_S, "kolejnosc_cech": cechy})
    df_s = pdn.skaluj(df, sk)
    wynik, info = {}, {}
    for zb in ("train", "val", "test"):
        idx = df.index[df["zbior"] == zb]
        o = pdn.utworz_okna(df_s.loc[idx], df.loc[idx], cechy, w, h)
        if o is None:
            raise ValueError(f"Zbiór {zb} nie ma okien - za długie okno lub horyzont?")
        X, y, naiwne, meta = o
        wynik[f"X_{zb}"], wynik[f"y_{zb}"] = X, y
        wynik[f"hr_teraz_{zb}"], wynik[f"hr_cel_{zb}"] = naiwne[:, 0], naiwne[:, 1]
        meta.to_csv(out / f"okna_{zb}.csv", index=False)
        info[zb] = {"jazdy": int(zbior.eq(zb).sum()), "okna": len(y)}
    np.savez_compressed(out / "dataset.npz", **wynik, cechy=np.array(cechy))
    (out / "skaler.json").write_text(json.dumps(sk, indent=2, ensure_ascii=False), encoding="utf-8")
    return info


@st.cache_resource(show_spinner=False)
def wczytaj_dane_modelu(folder: str, _znacznik: float):
    return tm.Dane(Path(folder))


def dane_modelu():
    f = st.session_state.folder_danych
    if not (f / "dataset.npz").exists():
        return None
    return wczytaj_dane_modelu(str(f), (f / "dataset.npz").stat().st_mtime)


def fig_do_st(fig):
    st.pyplot(fig, width="stretch")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Wykresy
# ---------------------------------------------------------------------------

def fig_krzywa(hist: pd.DataFrame, kolor, mae_naiwny):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    ax = axes[0]
    ax.plot(hist["epoka"], hist["strata_train"], color=kolor, label="uczące")
    ax.plot(hist["epoka"], hist["strata_val"], color=kolor, linestyle="--", label="walidujące")
    ax.set_yscale("log")
    ax.set_title("Błąd MSE w kolejnych epokach")
    ax.set_xlabel("Epoka")
    ax.set_ylabel("MSE (skala log)")
    ax.legend()
    ax = axes[1]
    ax.plot(hist["epoka"], hist["MAE_val"], color=kolor, label="MAE")
    ax.plot(hist["epoka"], hist["RMSE_val"], color=kolor, linestyle=":", label="RMSE")
    ax.axhline(mae_naiwny, color=C["naiwny"], linestyle="--", linewidth=1.2,
               label="MAE punktu odniesienia")
    ax.set_title("Metryki na zbiorze walidującym")
    ax.set_xlabel("Epoka")
    ax.set_ylabel("Błąd [bpm]")
    ax.legend()
    fig.tight_layout()
    return fig


def fig_przebieg(dane, prognozy: dict, ride_id):
    meta = dane.meta_test.copy()
    meta["timestamp_cel"] = pd.to_datetime(meta["timestamp_cel"], utc=True, format="mixed")
    m = (meta["ride_id"].astype(str) == str(ride_id)).to_numpy()
    t0 = meta.loc[m, "timestamp_cel"].iloc[0]
    t = ((meta.loc[m, "timestamp_cel"] - t0).dt.total_seconds() / 60).to_numpy()
    przerwa = np.r_[False, np.diff(t) > 0.2]

    def gap(v):
        v = v.astype(float).copy()
        v[przerwa] = np.nan
        return v

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(t, gap(dane.hr_cel_test[m]), color=C["prawda"], linewidth=1.6, label="tętno rzeczywiste")
    ax.plot(t, gap(dane.hr_teraz_test[m]), color=C["naiwny"], linewidth=1, linestyle="--",
            label="punkt odniesienia")
    for nazwa, pred in prognozy.items():
        ax.plot(t, gap(pred[m]), color=C[nazwa], linewidth=1.3, label=f"prognoza {tm.NAZWY[nazwa]}")
    ax.set_title(f"Jazda testowa {ride_id} ({t0:%Y-%m-%d})")
    ax.set_xlabel("Czas od startu [min]")
    ax.set_ylabel("Tętno [bpm]")
    ax.legend(ncol=4, loc="upper left", bbox_to_anchor=(0, -0.18), fontsize=9)
    fig.tight_layout()
    return fig


def fig_bledy(nazwa, pred, prawda):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    ax.scatter(prawda, pred, s=6, alpha=0.15, color=C[nazwa], linewidths=0)
    lo, hi = np.percentile(np.r_[prawda, pred], [0.5, 99.5])
    ax.plot([lo, hi], [lo, hi], color=C["ink"], linewidth=1.2, linestyle="--")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_title(f"{tm.NAZWY[nazwa]}: prognoza a rzeczywistość", fontsize=11)
    ax.set_xlabel("Tętno rzeczywiste [bpm]")
    ax.set_ylabel("Tętno przewidywane [bpm]")
    ax = axes[1]
    e = pred - prawda
    ax.hist(e, bins=60, range=(-30, 30), color=C[nazwa], edgecolor=C["surface"], linewidth=0.4)
    ax.axvline(0, color=C["ink"], linewidth=1)
    ax.set_title("Rozkład błędów", fontsize=11)
    ax.set_xlabel("Prognoza − rzeczywistość [bpm]")
    ax.set_ylabel("Liczba okien")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig


def fig_porownanie(wyniki: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    x = np.arange(len(wyniki))
    kol = [C[k] for k in wyniki["klucz"]]
    for i, (met, alpha) in enumerate([("MAE", 1.0), ("RMSE", 0.55)]):
        bars = ax.bar(x + (i - 0.5) * 0.36, wyniki[met], width=0.34, color=kol, alpha=alpha)
        for b, v in zip(bars, wyniki[met]):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom",
                    fontsize=8.5, color=C["ink2"])
    ax.set_xticks(x, wyniki["model"])
    ax.set_ylabel("Błąd [bpm]")
    ax.set_title("Zbiór testowy: MAE (pełny słupek) i RMSE (jasny)", fontsize=11)
    ax.grid(axis="x", visible=False)
    ax.margins(y=0.15)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Interfejs
# ---------------------------------------------------------------------------

st.title("🚴 Predykcja tętna z danych z jazd")
st.caption("Selekcja cech i predykcja wielowymiarowych szeregów czasowych z zastosowaniem "
           "sieci neuronowych (MLP, LSTM)")

zak_dane, zak_ucz, zak_test, zak_analizy = st.tabs(["Dane", "Uczenie", "Testowanie", "Analizy"])

# --- Dane -------------------------------------------------------------------
with zak_dane:
    sciezka = st.text_input("Plik z oczyszczonymi danymi (krok 5 s)", "csv/all_rides_clean_5s.csv")
    if not Path(sciezka).exists():
        st.error(f"Nie ma pliku {sciezka}. Najpierw uruchom analiza_statystyczna.py.")
    else:
        df = wczytaj_csv(sciezka)
        k1, k2, k3 = st.columns(3)
        k1.metric("Jazdy", df["ride_id"].nunique())
        k2.metric("Rekordy (co 5 s)", f"{len(df):,}".replace(",", " "))
        k3.metric("Godziny jazdy", f"{len(df) * 5 / 3600:.0f} h")

        st.subheader("Przygotowanie danych do modelu")
        dostepne = [c for c in df.select_dtypes("number").columns if c not in POMIN]
        cechy = st.multiselect("Cechy wejściowe (tętno jest zawsze)", dostepne,
                               default=[c for c in DOMYSLNE if c in dostepne],
                               format_func=lambda c: OPISY.get(c, c))
        if "heart_rate" not in cechy:
            cechy = ["heart_rate"] + cechy
        c1, c2, c3 = st.columns(3)
        okno = c1.select_slider("Okno wejściowe [s]", options=list(range(30, 301, 30)), value=120)
        horyzont = c2.select_slider("Horyzont prognozy [s]", options=list(range(10, 121, 5)),
                                    value=30)
        norm = c3.radio("Normalizacja", ["minmax", "zscore"], horizontal=True,
                        format_func={"minmax": "min-max [0, 1]", "zscore": "z-score"}.get)
        st.caption("Podział chronologiczny po jazdach: 70% uczące, 20% walidujące, 10% testowe. "
                   "Parametry normalizacji liczone tylko na zbiorze uczącym.")

        if st.button("Przygotuj dane", type="primary"):
            with st.spinner("Tworzenie okien czasowych..."):
                try:
                    info = przygotuj(df, cechy, okno, horyzont, norm, FOLDER_APP)
                    st.session_state.folder_danych = FOLDER_APP
                    st.session_state.modele = {}   # stare modele nie pasują do nowych cech
                    pl = {"train": "uczące", "val": "walidujące", "test": "testowe"}
                    st.success("Dane przygotowane: " + ", ".join(
                        f"{pl[k]} {v['okna']} okien ({v['jazdy']} jazd)" for k, v in info.items()))
                except ValueError as e:
                    st.error(str(e))

    st.divider()
    dane = dane_modelu()
    if dane is None:
        st.info("Brak przygotowanych danych. Kliknij „Przygotuj dane”.")
    else:
        st.subheader(f"Aktywny zbiór: `{st.session_state.folder_danych}`")
        st.write("Cechy: " + ", ".join(OPISY.get(c, c) for c in dane.cechy) +
                 f" · okno {dane.sk['okno_s']} s · horyzont {dane.sk['horyzont_s']} s · "
                 f"normalizacja {dane.sk['metoda']}")
        tab = pd.DataFrame({
            "zbiór": ["uczący", "walidujący", "testowy"],
            "okna": [len(dane.y_train), len(dane.y_val), len(dane.y_test)],
            "kształt X": [str(dane.X_train.shape), str(dane.X_val.shape), str(dane.X_test.shape)],
            "MAE punktu odniesienia [bpm]": [
                tm.metryki_bpm(getattr(dane, f"hr_teraz_{z}"), getattr(dane, f"hr_cel_{z}"))["MAE"]
                for z in ("train", "val", "test")],
        })
        st.dataframe(tab.round(3), hide_index=True, width="stretch")
        if st.session_state.folder_danych != FOLDER_APP and FOLDER_APP.joinpath("dataset.npz").exists():
            if st.button("Użyj danych przygotowanych w aplikacji"):
                st.session_state.folder_danych = FOLDER_APP
                st.rerun()

# --- Uczenie ----------------------------------------------------------------
with zak_ucz:
    dane = dane_modelu()
    if dane is None:
        st.info("Najpierw przygotuj dane w zakładce „Dane”.")
    else:
        lewa, prawa = st.columns([1, 2.4])
        with lewa:
            nazwa = st.radio("Model", ["lstm", "mlp"], horizontal=True,
                             format_func=tm.NAZWY.get)
            lr = st.select_slider("Współczynnik uczenia",
                                  options=[1e-4, 2e-4, 3e-4, 5e-4, 1e-3, 2e-3, 5e-3],
                                  value=5e-4 if nazwa == "lstm" else 3e-4,
                                  format_func=lambda v: f"{v:g}")
            epoki = st.slider("Maksymalna liczba epok", 5, 300, 100, step=5)
            cierpl = st.slider("Cierpliwość (epoki bez poprawy walidacji)", 2, 30, 10)
            batch = st.select_slider("Rozmiar paczki", [64, 128, 256, 512, 1024],
                                     value=256 if nazwa == "lstm" else 512)
            ukryte = st.select_slider("Neurony w warstwie ukrytej", [16, 32, 64, 128, 256], value=64)
            warstwy = st.slider("Liczba warstw", 1, 4, 2)
            dropout = st.slider("Dropout", 0.0, 0.6, 0.2, step=0.05)
            delta = st.checkbox("Przewiduj zmianę tętna (delta)", value=True)
            seed = st.number_input("Ziarno losowania", 0, 9999, 42)
            start = st.button("▶ Rozpocznij uczenie", type="primary", width="stretch")

        with prawa:
            mae_naiwny = tm.metryki_bpm(dane.hr_teraz_val, dane.hr_cel_val)["MAE"]
            if start:
                pasek = st.progress(0.0, text="Uczenie...")
                wsk = st.empty()
                wykres = st.empty()
                wiersze = []

                def po_epoce(ep, w):
                    wiersze.append(w)
                    h = pd.DataFrame(wiersze)
                    pasek.progress(ep / epoki, text=f"Epoka {ep} / {epoki} "
                                   f"(zatrzyma się po {cierpl} epokach bez poprawy)")
                    with wsk.container():
                        a, b, c = st.columns(3)
                        a.metric("MAE walidacji", f"{w['MAE_val']:.3f} bpm",
                                 f"{w['MAE_val'] - mae_naiwny:+.3f} vs odniesienie",
                                 delta_color="inverse")
                        b.metric("RMSE walidacji", f"{w['RMSE_val']:.3f} bpm")
                        c.metric("Najlepsze MAE", f"{h['MAE_val'].min():.3f} bpm")
                    with wykres.container():
                        fig_do_st(fig_krzywa(h, C[nazwa], mae_naiwny))

                model, hist, device = tm.ucz(
                    nazwa, dane, lr=lr, epoki=epoki, batch=batch, ukryte=ukryte, warstwy=warstwy,
                    dropout=dropout, cierpliwosc=cierpl, delta=delta, seed=int(seed),
                    callback=po_epoce, log=lambda *_: None)
                najl = int(hist["strata_val"].idxmin()) + 1
                pasek.progress(1.0, text=f"Gotowe: {len(hist)} epok, najlepsza epoka {najl} "
                                          f"(przywrócono jej wagi)")
                cfg = dict(lr=lr, epoki=epoki, batch=batch, ukryte=ukryte, warstwy=warstwy,
                           dropout=dropout, cierpliwosc=cierpl, seed=int(seed))
                st.session_state.modele[nazwa] = dict(model=model, hist=hist, device=device,
                                                      delta=delta, cfg=cfg)
                buf = io.BytesIO()
                torch.save({"stan": model.state_dict(), "parametry": cfg | {"model": nazwa},
                            "cechy": dane.cechy, "delta": delta}, buf)
                st.download_button(f"Pobierz wagi modelu ({nazwa}.pt)", buf.getvalue(),
                                   file_name=f"{nazwa}.pt")
                st.download_button("Pobierz historię uczenia (CSV)",
                                   hist.to_csv(sep=";", decimal=",", index=False).encode("utf-8-sig"),
                                   file_name=f"historia_{nazwa}.csv")
            elif nazwa in st.session_state.modele:
                h = st.session_state.modele[nazwa]["hist"]
                st.caption(f"Ostatnio nauczony model {tm.NAZWY[nazwa]}: "
                           f"{st.session_state.modele[nazwa]['cfg']}")
                fig_do_st(fig_krzywa(h, C[nazwa], mae_naiwny))
            else:
                st.info("Ustaw parametry i kliknij „Rozpocznij uczenie”. Wykres błędu będzie "
                        "się odświeżał po każdej epoce.")

# --- Testowanie -------------------------------------------------------------
with zak_test:
    dane = dane_modelu()
    if dane is None:
        st.info("Najpierw przygotuj dane.")
    else:
        with st.expander("Wczytaj zapisany model (.pt) zamiast uczyć od nowa"):
            plik = st.file_uploader("Plik wag modelu", type=["pt"])
            if plik is not None:
                zap = torch.load(io.BytesIO(plik.getvalue()), map_location="cpu", weights_only=False)
                p = zap["parametry"]
                if list(zap["cechy"]) != list(dane.cechy):
                    st.error(f"Model uczono na cechach {zap['cechy']}, a aktywne dane mają "
                             f"{dane.cechy}. Przygotuj dane z tymi samymi cechami.")
                else:
                    _, n_kr, n_c = dane.X_train.shape
                    m = tm.zbuduj_model(p["model"], n_kr, n_c, ukryte=p["ukryte"],
                                        warstwy=p["warstwy"], dropout=p["dropout"])
                    m.load_state_dict(zap["stan"])
                    st.session_state.modele[p["model"]] = dict(
                        model=m, hist=None, device="cpu", delta=zap.get("delta", True), cfg=p)
                    st.success(f"Wczytano model {tm.NAZWY[p['model']]}.")

        if not st.session_state.modele:
            st.info("Naucz model w zakładce „Uczenie” albo wczytaj zapisany plik .pt.")
        else:
            prognozy, wiersze = {}, []
            n = tm.metryki_bpm(dane.hr_teraz_test, dane.hr_cel_test)
            wiersze.append({"klucz": "naiwny", "model": tm.NAZWY["naiwny"], **n})
            for nazwa in ("mlp", "lstm"):
                if nazwa not in st.session_state.modele:
                    continue
                s = st.session_state.modele[nazwa]
                s["model"].to(s["device"])
                pred = tm.przewiduj(s["model"], dane.X_test, dane, s["delta"], s["device"])
                prognozy[nazwa] = pred
                wiersze.append({"klucz": nazwa, "model": tm.NAZWY[nazwa],
                                **tm.metryki_bpm(pred, dane.hr_cel_test)})
            wyniki = pd.DataFrame(wiersze)
            wyniki["poprawa MAE"] = (1 - wyniki["MAE"] / n["MAE"]).map("{:+.1%}".format)

            st.subheader("Wyniki na zbiorze testowym")
            kol = st.columns(len(wyniki))
            for c, w in zip(kol, wyniki.itertuples()):
                c.metric(w.model, f"MAE {w.MAE:.3f} bpm",
                         None if w.klucz == "naiwny" else f"{w.MAE - n['MAE']:+.3f} bpm",
                         delta_color="inverse")
                c.caption(f"RMSE {w.RMSE:.3f} · R² {w.R2:.3f}")
            l, p = st.columns([1.2, 1])
            with l:
                fig_do_st(fig_porownanie(wyniki))
            with p:
                st.dataframe(wyniki.drop(columns="klucz").round(3), hide_index=True,
                             width="stretch")
                st.markdown(
                    "**MAE** = (1/n) Σ |ŷᵢ − yᵢ| — średni błąd bezwzględny w bpm  \n"
                    "**RMSE** = √((1/n) Σ (ŷᵢ − yᵢ)²) — mocniej karze duże pomyłki  \n"
                    "**R²** = 1 − Σ(ŷᵢ − yᵢ)² / Σ(yᵢ − ȳ)² — część wyjaśnionej zmienności")

            st.subheader("Przebieg tętna na jeździe testowej")
            if dane.meta_test is not None:
                jazdy = dane.meta_test["ride_id"].value_counts().index.tolist()
                rid = st.selectbox("Jazda", jazdy)
                fig_do_st(fig_przebieg(dane, prognozy, rid))

            st.subheader("Analiza błędów")
            for nazwa, pred in prognozy.items():
                fig_do_st(fig_bledy(nazwa, pred, dane.hr_cel_test))

# --- Analizy ----------------------------------------------------------------
with zak_analizy:
    galerie = [("Analiza statystyczna", Path("wyniki/wykresy")),
               ("Selekcja cech", Path("selekcja")),
               ("Podział danych", Path("dane_model"))]
    jest = False
    for tytul, folder in galerie:
        obrazy = sorted(folder.glob("*.png")) if folder.exists() else []
        if not obrazy:
            continue
        jest = True
        st.subheader(tytul)
        wybor = st.selectbox("Wykres", obrazy, key=f"gal_{tytul}", format_func=lambda p: p.stem)
        st.image(str(wybor), width="stretch")
        tabele = sorted(folder.glob("*.csv")) if folder.name != "dane_model" else []
        if tabele:
            t = st.selectbox("Tabela", tabele, key=f"tab_{tytul}", format_func=lambda p: p.stem)
            st.dataframe(pd.read_csv(t, sep=";", decimal=","), hide_index=True,
                         width="stretch")
    if not jest:
        st.info("Brak wyników analiz. Uruchom analiza_statystyczna.py i selekcja_cech.py, "
                "a wykresy pojawią się tutaj.")
    tabele_stat = sorted(Path("wyniki").glob("*.csv")) if Path("wyniki").exists() else []
    if tabele_stat:
        st.subheader("Tabele analizy statystycznej")
        t = st.selectbox("Tabela", tabele_stat, format_func=lambda p: p.stem)
        st.dataframe(pd.read_csv(t, sep=";", decimal=","), hide_index=True,
                     width="stretch")
