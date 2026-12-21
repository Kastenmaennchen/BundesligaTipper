#!/usr/bin/env python3
"""Gegenprobe zu bayes_test.py: Kalibrierung (Korrektur knapper Ergebnisse, Unentschieden-Faktor, Schärfe)
für das Bayes-Modell bzw. die Mischung eigens gewählt (auf 2022/23–2024/25), dann Prüfung 2025/26 + 2026/27.

    python bayes_test2.py
"""
import itertools
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bundesliga_tipp as b  # noqa: E402
import bayes_test as bt  # noqa: E402
import verbesserung_test as v  # noqa: E402

BESTE = dict(q_tag=0.0002, q_saison=0.0, zurueck=1.0, wxg=0.7, unsicher=0.0)


def main():
    d = v.Daten()
    dc = d.rows
    alle = pickle.loads((b.DATA_DIR / "bayes_zeilen.pkl").read_bytes())
    by = alle[tuple(sorted(BESTE.items()))]
    kal0 = dict(rho_w=b.RHO_GEWICHT, draw_f=b.DRAW_FAKTOR, sch=b.SCHAERFE)
    for wm in (0.0, 0.5):
        print(f"\nMarktanteil {wm:.0%}")
        d.rows = dc
        ref = d.bewerte(d.mischen(d.markt(*v.AKTUELL), wm), kal0, tipps={})
        print(d.zeile("Dixon-Coles, Kalibrierung wie im Programm", ref))
        for wb in (0.25, 0.5, 1.0):
            d.rows = bt.misch_zeilen(dc, by, wb)
            lm = d.mischen(d.markt(*v.AKTUELL), wm)
            best = None
            for rw, df, sc in itertools.product((0.5, 1.0, 1.5), (1.0, 1.05, 1.1, 1.15, 1.2), (1.0, 1.1, 1.2, 1.3, 1.4)):
                r = d.bewerte(lm, dict(rho_w=rw, draw_f=df, sch=sc))
                val = r["ll"][d.aus].mean() + r["lle"][d.aus].mean()
                if best is None or val < best[0]:
                    best = (val, dict(rho_w=rw, draw_f=df, sch=sc))
            r = d.bewerte(lm, best[1], tipps={})
            k = best[1]
            print(d.zeile(f"Bayes {wb:.0%} (rho {k['rho_w']} Remis {k['draw_f']} Schärfe {k['sch']})", r, ref))
    d.rows = dc


if __name__ == "__main__":
    main()
