#!/usr/bin/env python3
"""Verbessern Wettquoten die Prognosen? Test an 2022/23 bis heute (1. Bundesliga), Modell-Prognosen
wie in opti_test.py („jetzt“, daten/opti_modelle.pkl). Quoten: football-data.co.uk (daten/footballdata/
D1_<saison>.csv, „Freitag“ = Spalten ohne C, „Schluss“ = mit C) und ESPN (daten/quoten_roh.json).

Einbau-Variante: aus den fairen 1-X-2- und Über/Unter-2,5-Wahrscheinlichkeiten des Marktes werden
erwartete Tore (λ, μ) bestimmt und mit denen des Modells geometrisch gemischt (Anteil w).
Auswahl von w auf 2022/23–2024/25, Prüfung auf 2025/26 + 2026/27.

    python quoten_test.py
"""
import csv
import json
import math
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import poisson

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bundesliga_tipp as b  # noqa: E402
import opti_test as ot  # noqa: E402
import quoten as q  # noqa: E402

FD = b.DATA_DIR / "footballdata"
ANBIETER = {"PS": "Pinnacle", "B365": "Bet365", "BW": "Bwin", "BF": "Betfair Sportsbook", "BFE": "Betfair-Börse",
            "WH": "William Hill", "1XB": "1xBet", "Avg": "Marktdurchschnitt", "Max": "Bestquoten"}


def _f(x):
    try:
        v = float(x)
        return v if v > 1.0 else None
    except (TypeError, ValueError):
        return None


def fd_laden(ms):
    """{match_id: {"Freitag": {anbieter: (h,d,a)}, "Schluss": {...}, "ou": {"Freitag": p_über, "Schluss": p_über}}}"""
    by_day = {}
    for m in ms:
        if m.league == "bl1":
            by_day.setdefault(m.kickoff.strftime("%Y-%m-%d"), []).append(m)
    out = {}
    for f in sorted(FD.glob("D1_*.csv")):
        for r in csv.DictReader(open(f, encoding="utf-8-sig")):
            try:
                d = datetime.strptime(r["Date"], "%d/%m/%Y").strftime("%Y-%m-%d")
            except (KeyError, ValueError):
                continue
            best = None
            for m in by_day.get(d, []):
                s = b._sim((m.home, m.home_full), r["HomeTeam"]) + b._sim((m.away, m.away_full), r["AwayTeam"])
                if best is None or s > best[0]:
                    best = (s, m)
            if not best or best[0] < 0.9:
                continue
            e = {"Freitag": {}, "Schluss": {}, "ou": {}}
            for k in ANBIETER:
                for zeit, c in (("Freitag", ""), ("Schluss", "C")):
                    t = tuple(_f(r.get(f"{k}{c}{x}")) for x in "HDA")
                    if all(t) and 0.98 < sum(1 / v for v in t) < 1.3:
                        e[zeit][k] = t
            for zeit, c in (("Freitag", ""), ("Schluss", "C")):
                o, u = _f(r.get(f"Avg{c}>2.5")), _f(r.get(f"Avg{c}<2.5"))
                if o and u:
                    e["ou"][zeit] = (1 / o) / (1 / o + 1 / u)
            out[best[1].id] = e
    return out


def markt_tore(p1x2, p_ueber=None):
    """λ, μ (unabhängige Poisson), die die Markt-Wahrscheinlichkeiten am besten treffen."""
    g = np.arange(11)

    def fehler(x):
        lam, mu = np.exp(x)
        mat = np.outer(poisson.pmf(g, lam), poisson.pmf(g, mu))
        p = np.array([np.tril(mat, -1).sum(), np.trace(mat), np.triu(mat, 1).sum()])
        f = np.sum((p - np.array(p1x2)) ** 2)
        if p_ueber is not None:
            tot = np.add.outer(g, g)
            f += (mat[tot > 2].sum() - p_ueber) ** 2
        return f
    r = minimize(fehler, np.log([1.5, 1.2]), method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-10})
    return tuple(np.exp(r.x))


def main():
    ot.setup()
    ms = [m for day in ot.G["days"] for m in day]
    runs = pickle.loads((b.DATA_DIR / "opti_modelle.pkl").read_bytes())
    rows = runs["jetzt"]
    assert len(rows) == len(ms)
    fd = fd_laden(ot.G["ms"])
    espn = json.loads((b.DATA_DIR / "quoten_roh.json").read_text("utf-8"))
    kal = (b.RHO_GEWICHT, b.DRAW_FAKTOR, b.SCHAERFE)
    o = np.array([0 if m.hg > m.ag else 1 if m.hg == m.ag else 2 for m in ms])
    seas = np.array([m.season for m in ms])
    modell = ot.bewerte(rows, *kal)[:, 1]
    print(f"{len(ms)} Spiele; football-data zugeordnet: {sum(m.id in fd for m in ms)}")

    print("\n1) Jeder Anbieter einzeln (faire Wahrscheinlichkeiten), Log-Loss an denselben Spielen wie das Modell")
    print("   Anbieter                      Zeit     | Spiele | Anbieter | Modell | Differenz")
    def zeige(name, zeit, probs):
        idx = [i for i, p in enumerate(probs) if p is not None]
        if len(idx) < 50:
            return
        ll = np.array([-math.log(probs[i][o[i]]) for i in idx])
        print(f"   {name:<29} {zeit:<8} | {len(idx):>6} | {ll.mean():.4f}   | {modell[idx].mean():.4f} | {ll.mean() - modell[idx].mean():+.4f}")
    for k, name in ANBIETER.items():
        for zeit in ("Freitag", "Schluss"):
            zeige(name, zeit, [q.fair(fd[m.id][zeit][k]) if m.id in fd and k in fd[m.id][zeit] else None for m in ms])
    for name in ("DraftKings", "ESPN BET", "Bet365", "Unibet"):
        for zeit, key in (("Eröffn.", "open"), ("Schluss", "close")):
            pr = []
            for m in ms:
                a = q.anbieter_quoten((espn.get(str(m.id)) or {}).get("quoten"))
                pr.append(q.fair(a[name][key]) if name in a and key in a[name] else None)
            zeige(f"{name} (ESPN)", zeit, pr)

    print("\n2) Einbau: erwartete Tore aus Markt (Durchschnitt Freitag, 1X2 + Über/Unter) mit Modell mischen")
    markt = []
    for m in ms:
        e = fd.get(m.id)
        if e and "Avg" in e["Freitag"]:
            markt.append(markt_tore(q.fair(e["Freitag"]["Avg"]), e["ou"].get("Freitag")))
        else:
            markt.append(None)
    hat = np.array([x is not None for x in markt])
    print(f"   Spiele mit Freitagsquoten: {hat.sum()} von {len(ms)}")
    ref = ot.bewerte(rows, *kal, mit_tipps=True)
    ergebnisse = {}
    for w in (0.0, 0.25, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        neu = []
        for r, mk in zip(rows, markt):
            if mk is None or w == 0:
                neu.append(r)
            else:
                lam = math.exp((1 - w) * math.log(r[2]) + w * math.log(mk[0]))
                mu = math.exp((1 - w) * math.log(r[3]) + w * math.log(mk[1]))
                neu.append((r[0], r[1], lam, mu, r[4], r[5], r[6]))
        a = ot.bewerte(neu, *kal, mit_tipps=True)
        ergebnisse[w] = a
        print(ot.zeile(f"Marktanteil {w:.0%}", a, ref))
    aus = np.isin(seas, ot.AUSWAHL)
    best = min(ergebnisse, key=lambda w: ergebnisse[w][aus, 1].mean())
    print(f"   beste Mischung nach Auswahl (Log-Loss): {best:.0%}")
    pickle.dump({"markt": markt, "best": best}, open(b.DATA_DIR / "quoten_test.pkl", "wb"))


if __name__ == "__main__":
    main()
