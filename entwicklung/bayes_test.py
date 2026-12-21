#!/usr/bin/env python3
"""Bringt ein dynamisches Bayes-Modell (bayes_modell.py) bessere Prognosen – allein oder gemischt
mit dem bisherigen Dixon-Coles-Modell? Walk-Forward an 2022/23 bis heute wie verbesserung_test.py:
jeder Spieltag nur mit Spielen vor dem ersten Anpfiff. Einstellungen gewählt auf 2022/23–2024/25,
geprüft auf 2025/26 + 2026/27. Alle Varianten werden auch mit den Wettquoten (50 %) bewertet.

    python bayes_test.py
"""
import itertools
import math
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bundesliga_tipp as b  # noqa: E402
import opti_test as ot  # noqa: E402
import verbesserung_test as v  # noqa: E402
from bayes_modell import BayesDynamisch  # noqa: E402


def bayes_zeilen(d, cfg):
    gruppen = {}
    for m in d.ms:
        gruppen.setdefault((m.season, m.matchday), []).append(m)
    punkte = [(min(x.kickoff for x in g), g) for g in gruppen.values()]
    mod = BayesDynamisch(**cfg)
    pr = mod.laufen(ot.G["ms"], ot.G["feats"].xg, punkte)
    rows = []
    for m, r in zip(d.ms, d.rows):
        lam, mu = pr[m.id]
        rows.append((r[0], r[1], lam, mu, r[4], r[5], r[6]))
    return rows


def misch_zeilen(r1, r2, w):
    """geometrische Mischung der erwarteten Tore (w = Anteil r2)"""
    return [(a[0], a[1], math.exp((1 - w) * math.log(a[2]) + w * math.log(c[2])),
             math.exp((1 - w) * math.log(a[3]) + w * math.log(c[3])), a[4], a[5], a[6]) for a, c in zip(r1, r2)]


def bewerte_zeilen(d, rows, w_markt, tipps=False):
    alt = d.rows
    d.rows = rows
    try:
        return d.bewerte(d.mischen(d.markt(*v.AKTUELL), w_markt), tipps={} if tipps else None)
    finally:
        d.rows = alt


def main():
    d = v.Daten()
    dc = d.rows
    print(f"{len(d.ms)} Spiele (Auswahl {d.aus.sum()}, Prüfung {d.pr.sum()})")
    cache = b.DATA_DIR / "bayes_zeilen.pkl"
    alle = pickle.loads(cache.read_bytes()) if cache.exists() else {}

    print("\n1) Bayes-Modell allein (ohne Quoten): Einstellungen nach Auswahl – Log-Loss 1X2 Auswahl/Prüfung")
    grid = list(itertools.product((0.00005, 0.0001, 0.0002, 0.0004), (0.0, 0.01, 0.03), (0.7, 0.85, 1.0), (0.3, 0.5, 0.7), (0.0, 1.0)))
    res = []
    for qt, qs, zr, wx, un in grid:
        cfg = dict(q_tag=qt, q_saison=qs, zurueck=zr, wxg=wx, unsicher=un)
        key = tuple(sorted(cfg.items()))
        if key not in alle:
            alle[key] = bayes_zeilen(d, cfg)
        r = bewerte_zeilen(d, alle[key], 0.0)
        res.append((r["ll"][d.aus].mean(), cfg, r))
    cache.write_bytes(pickle.dumps(alle))
    res.sort(key=lambda t: t[0])
    ref0 = bewerte_zeilen(d, dc, 0.0)
    print(d.zeile("Dixon-Coles (bisher)", ref0))
    for _, cfg, r in res[:6]:
        print(d.zeile("Bayes " + " ".join(f"{k}={x}" for k, x in cfg.items()), r, ref0))
    best_cfg = res[0][1]
    by = alle[tuple(sorted(best_cfg.items()))]

    print("\n2) Mischung Dixon-Coles + Bayes (Anteil Bayes), ohne und mit Wettquoten (50 %)")
    ref1 = bewerte_zeilen(d, dc, 0.5, tipps=True)
    print(d.zeile("Dixon-Coles + Quoten (jetzt im Programm)", ref1))
    for wb in (0.0, 0.25, 0.5, 0.75, 1.0):
        rows = misch_zeilen(dc, by, wb)
        print(d.zeile(f"Bayes-Anteil {wb:.0%}, ohne Quoten", bewerte_zeilen(d, rows, 0.0), ref0))
        print(d.zeile(f"Bayes-Anteil {wb:.0%}, mit Quoten", bewerte_zeilen(d, rows, 0.5, tipps=True), ref1))

    # Robustheit: zweitbeste Einstellungen in der Mischung
    print("\n3) Gegenprobe mit den nächstbesten Bayes-Einstellungen (Anteil 50 %, mit Quoten)")
    for _, cfg, _r in res[1:4]:
        rows = misch_zeilen(dc, alle[tuple(sorted(cfg.items()))], 0.5)
        print(d.zeile("Bayes " + " ".join(f"{k}={x}" for k, x in cfg.items()), bewerte_zeilen(d, rows, 0.5, tipps=True), ref1))


if __name__ == "__main__":
    main()
