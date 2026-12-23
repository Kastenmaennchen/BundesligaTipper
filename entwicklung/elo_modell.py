"""Elo-Modell: eine Zahl je Verein aus allen Spielen der 1. und 2. Bundesliga seit 2010/11 (football-data.co.uk).

Nach jedem Spiel:  R_heim += K · G · (S − E),  E = 1 / (1 + 10^(−(R_heim + H − R_gast) / 400)),
S = 1 / 0,5 / 0 und G = Gewicht für hohe Siege (1; 1,5 bei zwei Toren; (11 + Tore) / 8 ab drei). Zur neuen Saison rücken
alle Werte um den Anteil `rueck` zum Mittel ihrer Liga; Neulinge aus der 3. Liga beginnen mit dem mittleren Wert der Absteiger.
Aus dem Elo-Unterschied d werden erwartete Tore: log λ = a + b·d, log μ = c − e·d (Poisson-Regression auf
die Bundesligaspiele der fünf Jahre vor der Prognose).
"""
import csv
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

DATEN = Path(__file__).resolve().parent / "daten" / "elo"      # D1_<saison>.csv, D2_<saison>.csv


def laden(ordner=DATEN):
    out = []
    for f in sorted(ordner.glob("D[12]_*.csv")):
        liga, sai = f.stem.split("_")
        for r in csv.DictReader(open(f, encoding="utf-8-sig", errors="replace")):
            try:
                t = r["Date"]
                d = datetime.strptime(t, "%d/%m/%Y" if len(t) > 8 else "%d/%m/%y").date()
                out.append((d, liga, 2000 + int(sai[:2]), r["HomeTeam"], r["AwayTeam"], int(r["FTHG"]), int(r["FTAG"])))
            except (KeyError, ValueError, TypeError):
                continue
    return sorted(out, key=lambda x: x[0])


def poisson_reg(d, y, start):
    """log E[y] = p0 + p1·d (Newton)"""
    p = np.array(start, float)
    X = np.column_stack([np.ones_like(d), d])
    for _ in range(12):
        m = np.exp(X @ p)
        s = np.linalg.solve(X.T @ (X * m[:, None]), X.T @ (y - m))
        p += s
        if abs(s).max() < 1e-9:
            break
    return p


def lauf(spiele, zeitpunkte, K=20, G=True, rueck=0.2, H=65):
    """zeitpunkte: sortierte Liste (datum, [(heim, gast), …], saison). Prognosen (λ, μ) mit dem Stand vor diesem Tag."""
    R, liga_von, letzte = {}, {}, None
    hist_t, hist_d, hist_h, hist_a, aus = [], [], [], [], []
    k = 0

    def prognose(tag, paare):
        lo, t = np.searchsorted(hist_t, (tag - timedelta(days=1826)).toordinal()), len(hist_t)
        d, h, a = (np.array(x[lo:t], float) for x in (hist_d, hist_h, hist_a))
        ph, pa = poisson_reg(d, h, (0.5, 0.5)), poisson_reg(d, a, (0.2, -0.5))
        e = np.array([(R[x] - R[y]) / 400 for x, y in paare])
        return list(zip(np.exp(ph[0] + ph[1] * e), np.exp(pa[0] + pa[1] * e)))
    teams = {}
    for d, l, s, h, a, *_ in spiele:
        teams.setdefault((s, l), set()).update((h, a))
    for tag, liga, sai, h, a, hg, ag in spiele:
        while k < len(zeitpunkte) and zeitpunkte[k][0] <= tag:
            if zeitpunkte[k][2] != letzte:
                _saison(R, teams, zeitpunkte[k][2], letzte, rueck)
                letzte = zeitpunkte[k][2]
            aus.append(prognose(*zeitpunkte[k][:2]))
            k += 1
        if sai != letzte:
            _saison(R, teams, sai, letzte, rueck)
            letzte = sai
        diff = R[h] - R[a]
        if liga == "D1":
            hist_t.append(tag.toordinal()); hist_d.append(diff / 400); hist_h.append(hg); hist_a.append(ag)
        g = abs(hg - ag)
        w = (1.0 if g <= 1 else 1.5 if g == 2 else (11 + g) / 8) if G else 1.0
        x = K * w * ((1.0 if hg > ag else 0.5 if hg == ag else 0.0) - 1 / (1 + 10 ** (-(diff + H) / 400)))
        R[h] += x
        R[a] -= x
    while k < len(zeitpunkte):
        if zeitpunkte[k][2] != letzte:
            _saison(R, teams, zeitpunkte[k][2], letzte, rueck)
            letzte = zeitpunkte[k][2]
        aus.append(prognose(*zeitpunkte[k][:2]))
        k += 1
    return aus, R


def _saison(R, teams, neu, alt, rueck):
    if alt is None:
        for l, start in (("D1", 1600.0), ("D2", 1400.0)):
            for t in teams[(neu, l)]:
                R[t] = start
        return
    dabei = teams[(neu, "D1")] | teams[(neu, "D2")]
    weg = [R[t] for t in (teams[(alt, "D1")] | teams[(alt, "D2")]) - dabei]
    for t in dabei - (teams[(alt, "D1")] | teams[(alt, "D2")]):
        R[t] = float(np.mean(weg)) if weg else min(R.values())
    for l in ("D1", "D2"):
        m = np.mean([R[t] for t in teams[(neu, l)]])
        for t in teams[(neu, l)]:
            R[t] += rueck * (m - R[t])
