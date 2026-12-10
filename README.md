# Predykcja tętna z danych z jazd rowerowych

Selekcja cech i predykcja wielowymiarowych szeregów czasowych z zastosowaniem sieci neuronowych (MLP i LSTM). Projekt z przedmiotu „Analiza i wizualizacja danych”, Politechnika Świętokrzyska.

Model na podstawie ostatnich 120 s jazdy przewiduje tętno za 30 s.

## Wyniki (zbiór testowy)

| Model | MAE [bpm] | RMSE [bpm] | R² | Poprawa MAE |
|---|---|---|---|---|
| Punkt odniesienia („tętno się nie zmieni”) | 5,33 | 6,88 | 0,730 | – |
| MLP (lr = 0,0003, batch = 512) | 4,58 | 5,94 | 0,799 | 14,2% |
| LSTM (lr = 0,0005, batch = 256) | 4,49 | 5,85 | 0,804 | 15,9% |

## Dane

61 jazd (ok. 88 godzin) z zegarka Garmin, od listopada 2025 do października 2026, uzupełnionych o dane pogodowe z [Open-Meteo](https://open-meteo.com/). Podział chronologiczny po jazdach: 44 uczące, 10 walidujących, 7 testowych.

Cechy wejściowe: tętno, szacowana moc, prędkość, nachylenie, temperatura powietrza, czas od startu.

**Danych nie ma w repozytorium**, ponieważ zawierają lokalizację GPS i tętno. Aby uruchomić projekt, umieść własne pliki `.FIT` (lub `.ZIP` z Garmin Connect) w folderze `garmin/`.

## Instalacja

```powershell
py -m pip install garmin-fit-sdk pandas numpy matplotlib scipy scikit-learn torch streamlit
```

## Uruchomienie

```powershell
py przygotuj_zbior.py garmin    # FIT -> CSV, nachylenie, pogoda, cechy
py analiza_statystyczna.py      # czyszczenie, statystyki, korelacje, wykresy
py selekcja_cech.py             # selekcja cech
py przygotuj_dane.py            # okna czasowe i podział train/val/test
py trenuj_model.py              # uczenie i testowanie MLP oraz LSTM
py -m streamlit run app.py      # aplikacja w przeglądarce
```

Parametry z tabeli wyników:

```powershell
py trenuj_model.py --model mlp --lr 0.0003 --batch 512
py trenuj_model.py --model lstm --lr 0.0005
```
