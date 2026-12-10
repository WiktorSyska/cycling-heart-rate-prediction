"""
Uczenie i testowanie sieci neuronowych do predykcji tętna (analiza eksploracyjna, pkt 4 i 5).

Modele:
    mlp   - perceptron wielowarstwowy; okno (24 kroki x cechy) spłaszczone do wektora
    lstm  - sieć rekurencyjna LSTM; okno podawane krok po kroku jako szereg czasowy

Użycie (Windows, w folderze ze skryptem):
    py -m pip install torch
    py trenuj_model.py                         (oba modele, parametry domyślne)
    py trenuj_model.py --model lstm --lr 0.001 --epoki 200 --ukryte 64 --warstwy 2
    py trenuj_model.py --model mlp --cierpliwosc 5 --dropout 0.3

Parametry uczenia:
    --lr           współczynnik uczenia (Adam)                 domyślnie 0.001
    --epoki        maksymalna liczba epok                      domyślnie 100
    --batch        rozmiar paczki (mini-batch)                 domyślnie 256
    --ukryte       liczba neuronów w warstwie ukrytej          domyślnie 64
    --warstwy      liczba warstw ukrytych (MLP) / LSTM         domyślnie 2
    --dropout      odsetek wyłączanych neuronów (regularyzacja) domyślnie 0.2
    --cierpliwosc  ile epok bez poprawy błędu walidacji przed zatrzymaniem  domyślnie 10
    --bez-delta    model przewiduje tętno wprost, a nie jego zmianę

Wyniki w folderze modele/:
    {model}.pt                     wagi najlepszego modelu
    historia_{model}.csv           błąd i metryki w każdej epoce
    krzywa_uczenia_{model}.png     wykres błędu uczenia i walidacji w kolejnych epokach
    test_przebieg_{model}.png      tętno rzeczywiste vs przewidywane na jazdach testowych
    test_bledy_{model}.png         rozrzut prognoza/rzeczywistość + histogram błędów
    porownanie.png, wyniki_test.csv   porównanie modeli z punktem odniesienia
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

C = {"surface": "#fcfcfb", "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#898781",
     "grid": "#e1e0d9", "axis": "#c3c2b7",
     "mlp": "#2a78d6", "lstm": "#eb6834", "naiwny": "#898781", "prawda": "#0b0b0b"}
NAZWY = {"mlp": "MLP", "lstm": "LSTM", "naiwny": "Punkt odniesienia"}


# ---------------------------------------------------------------------------
# Dane
# ---------------------------------------------------------------------------

class Dane:
    """Wczytuje dataset.npz i skaler.json z przygotuj_dane.py."""

    def __init__(self, folder: Path):
        d = np.load(folder / "dataset.npz")
        self.sk = json.loads((folder / "skaler.json").read_text(encoding="utf-8"))
        self.cechy = list(d["cechy"])
        self.i_hr = self.cechy.index("heart_rate")
        p = self.sk["cechy"]["heart_rate"]
        if self.sk["metoda"] == "minmax":
            self.skala, self.przes = p["max"] - p["min"], p["min"]
        else:
            self.skala, self.przes = p["std"], p["mean"]
        for zb in ("train", "val", "test"):
            setattr(self, f"X_{zb}", d[f"X_{zb}"])
            setattr(self, f"y_{zb}", d[f"y_{zb}"])
            setattr(self, f"hr_teraz_{zb}", d[f"hr_teraz_{zb}"])
            setattr(self, f"hr_cel_{zb}", d[f"hr_cel_{zb}"])
        meta = folder / "okna_test.csv"
        self.meta_test = pd.read_csv(meta) if meta.exists() else None

    def do_bpm(self, y_skal):
        return y_skal * self.skala + self.przes


# ---------------------------------------------------------------------------
# Modele
# ---------------------------------------------------------------------------

class MLP(nn.Module):
    def __init__(self, n_krokow, n_cech, ukryte=64, warstwy=2, dropout=0.2):
        super().__init__()
        bloki, wej = [nn.Flatten()], n_krokow * n_cech
        for _ in range(warstwy):
            bloki += [nn.Linear(wej, ukryte), nn.ReLU(), nn.Dropout(dropout)]
            wej = ukryte
        bloki.append(nn.Linear(wej, 1))
        self.siec = nn.Sequential(*bloki)

    def forward(self, x):
        return self.siec(x).squeeze(-1)


class LSTM(nn.Module):
    def __init__(self, n_krokow, n_cech, ukryte=64, warstwy=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_cech, ukryte, num_layers=warstwy, batch_first=True,
                            dropout=dropout if warstwy > 1 else 0.0)
        self.wyjscie = nn.Sequential(nn.Dropout(dropout), nn.Linear(ukryte, 1))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.wyjscie(out[:, -1]).squeeze(-1)   # stan po ostatnim kroku okna


def zbuduj_model(nazwa, n_krokow, n_cech, **kw):
    return {"mlp": MLP, "lstm": LSTM}[nazwa](n_krokow, n_cech, **kw)


# ---------------------------------------------------------------------------
# Uczenie
# ---------------------------------------------------------------------------

def metryki_bpm(pred, prawda):
    e = pred - prawda
    ss_tot = ((prawda - prawda.mean()) ** 2).sum()
    return {"MAE": float(np.abs(e).mean()), "RMSE": float(np.sqrt((e ** 2).mean())),
            "R2": float(1 - (e ** 2).sum() / ss_tot)}


def przewiduj(model, X, dane: Dane, delta: bool, device, batch=2048):
    """Zwraca prognozę tętna w bpm."""
    model.eval()
    wyn = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            xb = torch.from_numpy(X[i:i + batch]).to(device)
            out = model(xb)
            if delta:
                out = out + xb[:, -1, dane.i_hr]
            wyn.append(out.cpu().numpy())
    return dane.do_bpm(np.concatenate(wyn))


def ucz(nazwa, dane: Dane, lr=1e-3, epoki=100, batch=256, ukryte=64, warstwy=2,
        dropout=0.2, cierpliwosc=10, delta=True, seed=42, callback=None, log=print):
    """Uczy model. callback(epoka, wiersz_historii) wywoływany po każdej epoce
    (np. do odświeżania wykresu w interfejsie)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _, n_krokow, n_cech = dane.X_train.shape
    model = zbuduj_model(nazwa, n_krokow, n_cech, ukryte=ukryte, warstwy=warstwy,
                         dropout=dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    strata = nn.MSELoss()

    Xtr = torch.from_numpy(dane.X_train)
    ytr = torch.from_numpy(dane.y_train)
    if delta:  # cel = zmiana tętna względem ostatniego kroku okna
        ytr = ytr - Xtr[:, -1, dane.i_hr]
    Xv, yv = torch.from_numpy(dane.X_val).to(device), torch.from_numpy(dane.y_val).to(device)
    yv_cel = yv - Xv[:, -1, dane.i_hr] if delta else yv

    n_param = sum(p.numel() for p in model.parameters())
    log(f"\n=== {NAZWY[nazwa]} ({n_param:,} parametrów".replace(",", " ") + f", urządzenie: {device}) ===")

    historia, najlepszy, stan, bez_poprawy = [], np.inf, None, 0
    for ep in range(1, epoki + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(len(Xtr))
        suma, n = 0.0, 0
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            xb, yb = Xtr[idx].to(device), ytr[idx].to(device)
            opt.zero_grad()
            l = strata(model(xb), yb)
            l.backward()
            opt.step()
            suma += l.item() * len(idx)
            n += len(idx)
        strata_train = suma / n

        model.eval()
        with torch.no_grad():
            pred_v = torch.cat([model(Xv[i:i + 4096]) for i in range(0, len(Xv), 4096)])
            strata_val = strata(pred_v, yv_cel).item()
        m_val = metryki_bpm(przewiduj(model, dane.X_val, dane, delta, device), dane.hr_cel_val)

        wiersz = {"epoka": ep, "strata_train": strata_train, "strata_val": strata_val,
                  "MAE_val": m_val["MAE"], "RMSE_val": m_val["RMSE"], "czas_s": time.time() - t0}
        historia.append(wiersz)
        poprawa = strata_val < najlepszy
        if poprawa:
            najlepszy, bez_poprawy = strata_val, 0
            stan = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bez_poprawy += 1
        log(f"  epoka {ep:3d}  strata train {strata_train:.5f}  val {strata_val:.5f}  "
            f"MAE val {m_val['MAE']:.2f} bpm  RMSE val {m_val['RMSE']:.2f} bpm"
            f"{'  *' if poprawa else ''}")
        if callback:
            callback(ep, wiersz)
        if bez_poprawy >= cierpliwosc:
            log(f"  zatrzymanie: błąd walidacji nie zmalał przez {cierpliwosc} epok")
            break

    model.load_state_dict(stan)   # wracamy do wag z najniższym błędem walidacji
    najl_ep = int(pd.DataFrame(historia)["strata_val"].idxmin()) + 1
    log(f"  najlepsza epoka: {najl_ep}")
    return model, pd.DataFrame(historia), device


# ---------------------------------------------------------------------------
# Wykresy
# ---------------------------------------------------------------------------

def styl():
    plt.rcParams.update({
        "figure.facecolor": C["surface"], "axes.facecolor": C["surface"],
        "savefig.facecolor": C["surface"], "font.size": 10, "axes.titlesize": 12,
        "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelcolor": C["ink2"], "axes.edgecolor": C["axis"],
        "xtick.color": C["muted"], "ytick.color": C["muted"],
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": C["grid"], "grid.linewidth": 0.6, "axes.axisbelow": True,
        "legend.frameon": False, "lines.linewidth": 2,
    })


def wykres_krzywej(nazwa, hist: pd.DataFrame, mae_naiwny, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ax = axes[0]
    ax.plot(hist["epoka"], hist["strata_train"], color=C[nazwa], label="uczące")
    ax.plot(hist["epoka"], hist["strata_val"], color=C[nazwa], linestyle="--", label="walidujące")
    best = hist["strata_val"].idxmin()
    ax.scatter(hist.loc[best, "epoka"], hist.loc[best, "strata_val"], s=60, color=C[nazwa],
               edgecolor=C["surface"], linewidth=2, zorder=3)
    ax.annotate(f"najlepsza epoka {hist.loc[best, 'epoka']}",
                (hist.loc[best, "epoka"], hist.loc[best, "strata_val"]),
                xytext=(8, 10), textcoords="offset points", fontsize=9)
    ax.set_yscale("log")
    ax.set_title(f"{NAZWY[nazwa]}: błąd MSE w kolejnych epokach")
    ax.set_xlabel("Epoka")
    ax.set_ylabel("MSE (dane znormalizowane, skala log)")
    ax.legend()

    ax = axes[1]
    ax.plot(hist["epoka"], hist["MAE_val"], color=C[nazwa], label="MAE")
    ax.plot(hist["epoka"], hist["RMSE_val"], color=C[nazwa], linestyle=":", label="RMSE")
    ax.axhline(mae_naiwny, color=C["naiwny"], linestyle="--", linewidth=1.2)
    ax.text(hist["epoka"].max(), mae_naiwny, "MAE punktu odniesienia", ha="right", va="bottom",
            fontsize=8, color=C["ink2"])
    ax.set_title("Metryki na zbiorze walidującym")
    ax.set_xlabel("Epoka")
    ax.set_ylabel("Błąd [bpm]")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def wykres_przebiegu(prognozy: dict, dane: Dane, path, n_jazd=2):
    meta = dane.meta_test
    if meta is None:
        return
    meta = meta.copy()
    meta["timestamp_cel"] = pd.to_datetime(meta["timestamp_cel"], utc=True, format="mixed")
    jazdy = meta["ride_id"].value_counts().index[:n_jazd]
    fig, axes = plt.subplots(len(jazdy), 1, figsize=(12, 3.4 * len(jazdy)), squeeze=False)
    for ax, rid in zip(axes[:, 0], jazdy):
        m = (meta["ride_id"] == rid).to_numpy()
        t0 = meta.loc[m, "timestamp_cel"].iloc[0]
        t = (meta.loc[m, "timestamp_cel"] - t0).dt.total_seconds() / 60
        # przerwy (postoje) jako puste miejsca na wykresie
        przerwa = np.r_[False, np.diff(t.to_numpy()) > 0.2]
        def z_przerwami(v):
            v = v.astype(float).copy()
            v[przerwa] = np.nan
            return v
        ax.plot(t, z_przerwami(dane.hr_cel_test[m]), color=C["prawda"], linewidth=1.6,
                label="tętno rzeczywiste")
        ax.plot(t, z_przerwami(dane.hr_teraz_test[m]), color=C["naiwny"], linewidth=1,
                linestyle="--", label="punkt odniesienia (tętno sprzed 30 s)")
        for nazwa, pred in prognozy.items():
            ax.plot(t, z_przerwami(pred[m]), color=C[nazwa], linewidth=1.3,
                    label=f"prognoza {NAZWY[nazwa]}")
        ax.set_title(f"Jazda testowa {rid} ({t0:%Y-%m-%d})", fontsize=11)
        ax.set_ylabel("Tętno [bpm]")
    axes[-1, 0].set_xlabel("Czas od startu [min]")
    uchwyty, etykiety = axes[0, 0].get_legend_handles_labels()
    axes[-1, 0].legend(uchwyty, etykiety, ncol=4, loc="upper left", bbox_to_anchor=(0, -0.22),
                       fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def wykres_bledow(nazwa, pred, prawda, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    ax = axes[0]
    ax.scatter(prawda, pred, s=6, alpha=0.15, color=C[nazwa], linewidths=0)
    lo, hi = np.percentile(np.r_[prawda, pred], [0.5, 99.5])
    ax.plot([lo, hi], [lo, hi], color=C["ink"], linewidth=1.2, linestyle="--")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_title(f"{NAZWY[nazwa]}: prognoza a rzeczywistość (zbiór testowy)", fontsize=11)
    ax.set_xlabel("Tętno rzeczywiste [bpm]")
    ax.set_ylabel("Tętno przewidywane [bpm]")
    ax = axes[1]
    e = pred - prawda
    ax.hist(e, bins=60, range=(-30, 30), color=C[nazwa], edgecolor=C["surface"], linewidth=0.4)
    ax.axvline(0, color=C["ink"], linewidth=1)
    ax.set_title("Rozkład błędów prognozy", fontsize=11)
    ax.set_xlabel("Błąd = prognoza − rzeczywistość [bpm]")
    ax.set_ylabel("Liczba okien")
    ax.text(0.98, 0.95, f"średni błąd {e.mean():+.2f}\nσ {e.std():.2f}", transform=ax.transAxes,
            ha="right", va="top", fontsize=9, color=C["ink2"])
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def wykres_porownania(wyniki: pd.DataFrame, historie: dict, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    ax = axes[0]
    x = np.arange(len(wyniki))
    kol = [C[k] for k in wyniki["klucz"]]
    for i, (met, alpha) in enumerate([("MAE", 1.0), ("RMSE", 0.55)]):
        bars = ax.bar(x + (i - 0.5) * 0.36, wyniki[met], width=0.34, color=kol, alpha=alpha,
                      label=met)
        for b, v in zip(bars, wyniki[met]):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom",
                    fontsize=8.5, color=C["ink2"])
    ax.set_xticks(x, wyniki["model"])
    ax.set_ylabel("Błąd [bpm]")
    ax.set_title("Błąd na zbiorze testowym (pełny słupek MAE, jasny RMSE)", fontsize=11)
    ax.grid(axis="x", visible=False)
    ax.margins(y=0.15)

    ax = axes[1]
    for nazwa, h in historie.items():
        ax.plot(h["epoka"], h["MAE_val"], color=C[nazwa], label=NAZWY[nazwa])
    naiwny = wyniki.loc[wyniki["klucz"] == "naiwny", "MAE_val"]
    if len(naiwny):
        ax.axhline(naiwny.iloc[0], color=C["naiwny"], linestyle="--", linewidth=1.2,
                   label="punkt odniesienia")
    ax.set_title("MAE walidacji w kolejnych epokach", fontsize=11)
    ax.set_xlabel("Epoka")
    ax.set_ylabel("MAE [bpm]")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Uczenie MLP / LSTM do predykcji tętna")
    ap.add_argument("--model", choices=["mlp", "lstm", "oba"], default="oba")
    ap.add_argument("--dane", type=Path, default=Path("dane_model"))
    ap.add_argument("--out", type=Path, default=Path("modele"))
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epoki", type=int, default=100)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--ukryte", type=int, default=64)
    ap.add_argument("--warstwy", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--cierpliwosc", type=int, default=10)
    ap.add_argument("--bez-delta", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    if not (a.dane / "dataset.npz").exists():
        sys.exit(f"Nie ma {a.dane / 'dataset.npz'} - najpierw uruchom przygotuj_dane.py")
    a.out.mkdir(parents=True, exist_ok=True)
    styl()
    dane = Dane(a.dane)
    delta = not a.bez_delta
    print(f"Dane: {len(dane.y_train)} / {len(dane.y_val)} / {len(dane.y_test)} okien "
          f"(uczące / walidujące / testowe), cechy: {', '.join(dane.cechy)}")
    print(f"Cel: {'zmiana tętna (delta)' if delta else 'tętno wprost'} "
          f"za {dane.sk['horyzont_s']} s")

    m_naiwny_val = metryki_bpm(dane.hr_teraz_val, dane.hr_cel_val)
    m_naiwny = metryki_bpm(dane.hr_teraz_test, dane.hr_cel_test)
    wiersze = [{"klucz": "naiwny", "model": NAZWY["naiwny"], **m_naiwny,
                "MAE_val": m_naiwny_val["MAE"], "epoki": 0, "parametry": "-"}]

    modele = ["mlp", "lstm"] if a.model == "oba" else [a.model]
    prognozy, historie = {}, {}
    for nazwa in modele:
        model, hist, device = ucz(nazwa, dane, lr=a.lr, epoki=a.epoki, batch=a.batch,
                                  ukryte=a.ukryte, warstwy=a.warstwy, dropout=a.dropout,
                                  cierpliwosc=a.cierpliwosc, delta=delta, seed=a.seed)
        hist.to_csv(a.out / f"historia_{nazwa}.csv", sep=";", decimal=",", index=False)
        torch.save({"stan": model.state_dict(), "parametry": vars(a) | {"model": nazwa},
                    "cechy": dane.cechy, "delta": delta}, a.out / f"{nazwa}.pt")
        wykres_krzywej(nazwa, hist, m_naiwny_val["MAE"], a.out / f"krzywa_uczenia_{nazwa}.png")

        pred = przewiduj(model, dane.X_test, dane, delta, device)
        m = metryki_bpm(pred, dane.hr_cel_test)
        prognozy[nazwa], historie[nazwa] = pred, hist
        wykres_bledow(nazwa, pred, dane.hr_cel_test, a.out / f"test_bledy_{nazwa}.png")
        wiersze.append({"klucz": nazwa, "model": NAZWY[nazwa], **m,
                        "MAE_val": hist["MAE_val"].min(), "epoki": len(hist),
                        "parametry": f"lr={a.lr}, ukryte={a.ukryte}, warstwy={a.warstwy}, "
                                     f"dropout={a.dropout}, batch={a.batch}"})
        for_model = {nazwa: pred}
        wykres_przebiegu(for_model, dane, a.out / f"test_przebieg_{nazwa}.png")

    wyniki = pd.DataFrame(wiersze)
    wyniki["poprawa_MAE_vs_odniesienie"] = (1 - wyniki["MAE"] / m_naiwny["MAE"]).map("{:+.1%}".format)
    wyniki.drop(columns="klucz").round(3).to_csv(a.out / "wyniki_test.csv", sep=";", decimal=",",
                                                 index=False, encoding="utf-8-sig")
    if len(modele) > 1:
        wykres_porownania(wyniki, historie, a.out / "porownanie.png")
        wykres_przebiegu(prognozy, dane, a.out / "test_przebieg_porownanie.png")

    print("\n=== Wyniki na zbiorze testowym ===")
    print(wyniki[["model", "MAE", "RMSE", "R2", "poprawa_MAE_vs_odniesienie", "epoki"]]
          .round(3).to_string(index=False))
    print(f"\nWykresy i wagi modeli zapisane w folderze '{a.out}'.")


if __name__ == "__main__":
    main()
