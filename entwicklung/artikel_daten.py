#!/usr/bin/env python3
"""Zahlen für die Abbildungen des Artikels (artikel/index.html): Log-Loss je Saison für Modell,
Markt und Mischung, Kalibrierung der Mischung, Tipp-Kennzahlen je Saison.
Ergebnis: daten/artikel_zahlen.json

    python artikel_daten.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bundesliga_tipp as b  # noqa: E402
import verbesserung_test as v  # noqa: E402


def main():
    d = v.Daten()
    markt = d.markt(*v.AKTUELL)
    out = {"saisons": {}, "kalibrierung": [], "n": len(d.ms)}
    res = {w: d.bewerte(d.mischen(markt, w), tipps={}) for w in (0.0, 0.5, 1.0)}
    for s in sorted(set(d.saison)):
        idx = d.saison == s
        out["saisons"][int(s)] = {
            "spiele": int(idx.sum()),
            "modell": float(res[0.0]["ll"][idx].mean()),
            "mischung": float(res[0.5]["ll"][idx].mean()),
            "markt": float(res[1.0]["ll"][idx].mean()),
            "tendenz": float(res[0.5]["tend"][idx].mean()),
            "exakt": float(res[0.5]["exakt"][idx].mean()),
            "punkte": float(res[0.5]["pkt"][idx].mean()),
        }
    # Kalibrierung: alle drei Ausgänge je Spiel, Mischung wie im Programm
    lm = d.mischen(markt, 0.5)
    ps, hit = [], []
    for (lam, mu, rho), o in zip(lm, d.o):
        mat = v.matrix(lam, mu, rho)
        p = [mat[k].sum() for k in v.MASKS]
        for k in range(3):
            ps.append(p[k])
            hit.append(1.0 if o == k else 0.0)
    ps, hit = np.array(ps), np.array(hit)
    kanten = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]
    for a, c in zip(kanten[:-1], kanten[1:]):
        m = (ps >= a) & (ps < c)
        if m.sum() >= 10:
            out["kalibrierung"].append({"von": a, "bis": c, "n": int(m.sum()),
                                        "vorhergesagt": float(ps[m].mean()), "eingetreten": float(hit[m].mean())})
    # Häufigkeit der Ergebnisse vs. Tipps (Mischung)
    erg = {}
    for h, a in d.erg:
        erg[f"{min(h, 5)}:{min(a, 5)}"] = erg.get(f"{min(h, 5)}:{min(a, 5)}", 0) + 1
    out["ergebnisse"] = dict(sorted(erg.items(), key=lambda kv: -kv[1])[:12])
    (b.DATA_DIR / "artikel_zahlen.json").write_text(json.dumps(out, indent=1), "utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
