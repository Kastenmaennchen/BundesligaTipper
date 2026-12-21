#!/usr/bin/env python3
"""Hängt die beste Tipp-Regel vom Punkteschema der Tipprunde ab? Vergleich der jetzigen Regel mit dem Tipp nach
erwarteten Punkten für verschiedene Schemata, je mit der Begrenzung auf 6 gleiche Ergebnisse (2:1 = 1:2).
Prognosen aus quoten_nachpruefung.py (vorher laufen lassen), Mischung mit Markt wie im Programm.

    python punkteschema_test.py
"""
import math
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bundesliga_tipp as b  # noqa: E402
import opti_test as ot  # noqa: E402
import verbesserung_test as v  # noqa: E402

# (exakt, Tordifferenz, Tendenz, Remis nicht exakt)
SCHEMATA = {"4/3/2, Remis daneben 3 (bisher angenommen)": (4, 3, 2, 3), "4/3/2, Remis daneben 2": (4, 3, 2, 2),
            "3/2/1, Remis daneben 1": (3, 2, 1, 1), "3 exakt / 1 Tendenz": (3, 1, 1, 1), "5 exakt / 2 Tendenz": (5, 2, 2, 2)}


def tabelle(e, d, t, r):
    P = np.zeros((7, 7, len(v.G), len(v.G)))
    for a in range(7):
        for c in range(7):
            for h in v.G:
                for g in v.G:
                    P[a, c, h, g] = e if (a, c) == (h, g) else (r if a == c else d if a - c == h - g else t) \
                        if np.sign(a - c) == np.sign(h - g) else 0
    return P


def main():
    ot.setup()
    ms = [m for day in ot.G["days"] for m in day]
    z = pickle.loads((b.DATA_DIR / "nachpruefung_zeilen.pkl").read_bytes())
    assert z["ids"] == [m.id for m in ms], "erst quoten_nachpruefung.py laufen lassen"
    fd, w = v.fd_laden(ot.G["ms"]), b.QUOTEN_ANTEIL
    lm = []
    for m, (_, _, lam, mu, rho, _, _) in zip(ms, z["rows"]):
        mk = v.markt_lesen(fd[m.id], "Avg", "Avg", None, "") if m.id in fd else None
        if mk:
            a, c = v.markt_tore(mk)
            lam, mu = math.exp((1 - w) * math.log(lam) + w * math.log(a)), math.exp((1 - w) * math.log(mu) + w * math.log(c))
        lm.append((lam, mu, rho))
    mats = [v.matrix(*x) for x in lm]
    tm = [v.matrix(*x, draw_f=b.TIPP_REMIS) for x in lm]
    s = np.array([m.season for m in ms])
    aus, pr = np.isin(s, (2022, 2023, 2024)), np.isin(s, (2025, 2026))

    def begrenzt(preds):
        tage = {}
        for m, p in zip(ms, preds):
            tage.setdefault((m.season, m.matchday), []).append(p)
        for t in tage.values():
            b.begrenze_tipps(t)
        return [p["tipp"] for p in preds]
    jetzt = begrenzt([v.tipp_heuristik(tm[i], x[0], x[1], b.TIPP_NAEHE, b.TIPP_SPREIZUNG) for i, x in enumerate(lm)])
    print(f"{len(ms)} Spiele. Punkte je Spiel (Auswahl / Prüfung); Differenz ± Standardfehler")
    for name, sch in SCHEMATA.items():
        P = tabelle(*sch)
        preds = []
        for mat in mats:
            e = np.einsum("ijkl,kl->ij", P, mat)
            o = np.dstack(np.unravel_index(np.argsort(-e, axis=None), e.shape))[0]
            preds.append({"tipp": [int(o[0][0]), int(o[0][1])], "tipp_kandidaten": [[int(a), int(c), float(e[a, c])] for a, c in o[:15]]})
        neu = begrenzt(preds)
        pk = lambda T: np.array([P[t[0], t[1], min(m.hg, 10), min(m.ag, 10)] for t, m in zip(T, ms)])
        a, c = pk(jetzt), pk(neu)
        d = c - a
        se = lambda k: d[k].std(ddof=1) / math.sqrt(k.sum())
        print(f"  {name:<44} jetzige Regel {a[aus].mean():.3f}/{a[pr].mean():.3f} | nach erwarteten Punkten {c[aus].mean():.3f}/{c[pr].mean():.3f}"
              f" | {d[aus].mean():+.3f} ± {se(aus):.3f} / {d[pr].mean():+.3f} ± {se(pr):.3f} | alle {d.mean():+.3f} ± {d.std(ddof=1) / math.sqrt(len(d)):.3f}"
              f" | andere Tipps {np.mean([t != u for t, u in zip(jetzt, neu)]):.0%}, Remis-Tipps {np.mean([t[0] == t[1] for t in jetzt]):.0%}→{np.mean([t[0] == t[1] for t in neu]):.0%}")


if __name__ == "__main__":
    main()
