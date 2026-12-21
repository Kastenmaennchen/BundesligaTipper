#!/usr/bin/env python3
"""Was brächte ein Lauf kurz vor Anpfiff? Obergrenze: Ausfälle aus der echten Startelf statt aus dem letzten
Kader und Schlussquoten statt Freitagsquoten. Walk-Forward seit 2022/23, Mischung mit Markt wie im Programm.

    python spaet_test.py
"""
import math
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bundesliga_tipp as b  # noqa: E402
import opti_test as ot  # noqa: E402
import verbesserung_test as v  # noqa: E402


def tag(job):
    modus, i = job
    ot.G["feats"].absence_mode = modus
    day = ot.G["days"][i]
    md = b.DixonColes(b.XI_GRID[0], b.REG_GRID[0], b.WXG_GRID[0]).fit(ot.G["ms"], day[0].kickoff, ot.G["feats"])
    return job, [(*md.expected_goals(m), md.rho) for m in day]


def main():
    ot.setup()
    days = ot.G["days"]
    ms = [m for d in days for m in d]
    with mp.get_context("fork").Pool(4) as pool:
        r = dict(pool.map(tag, [(mo, i) for mo in ("vorher", "aufstellung") for i in range(len(days))], chunksize=4))
    zeilen = {mo: [x for i in range(len(days)) for x in r[(mo, i)]] for mo in ("vorher", "aufstellung")}
    fd, w = v.fd_laden(ot.G["ms"]), b.QUOTEN_ANTEIL
    markt = {}
    for zeit in ("", "C"):
        mk = [v.markt_lesen(fd[m.id], "Avg", "Avg", None, zeit) if m.id in fd else None for m in ms]
        markt[zeit] = [v.markt_tore(x) if x else None for x in mk]
    hat = np.array([a is not None and c is not None for a, c in zip(markt[""], markt["C"])])
    s = np.array([m.season for m in ms])
    teile = [("Auswahl", np.isin(s, (2022, 2023, 2024)) & hat), ("Prüfung", np.isin(s, (2025, 2026)) & hat), ("alle", hat)]

    def werte(modus, zeit):
        ll, preds, tage = [], [], {}
        for m, (lam, mu, rho), mk in zip(ms, zeilen[modus], markt[zeit]):
            if mk and zeit is not None:
                lam, mu = (math.exp((1 - w) * math.log(x) + w * math.log(y)) for x, y in ((lam, mk[0]), (mu, mk[1])))
            mat = v.matrix(lam, mu, rho)
            ll.append(-math.log(mat[v.MASKS[0 if m.hg > m.ag else 1 if m.hg == m.ag else 2]].sum()))
            p = v.tipp_heuristik(v.matrix(lam, mu, rho, draw_f=b.TIPP_REMIS), lam, mu, b.TIPP_NAEHE, b.TIPP_SPREIZUNG)
            preds.append(p); tage.setdefault((m.season, m.matchday), []).append(p)
        for t in tage.values():
            b.begrenze_tipps(t)
        return np.array(ll), np.array([v.punkte(*p["tipp"], m.hg, m.ag) for p, m in zip(preds, ms)])
    ref = werte("vorher", "")
    print(f"{int(hat.sum())} Spiele mit beiden Quoten; Unterschied zu heute (letzter Kader, Freitagsquoten)")
    for name, mo, zeit in (("echte Startelf", "aufstellung", ""), ("Schlussquoten", "vorher", "C"), ("beides", "aufstellung", "C")):
        x = werte(mo, zeit)
        txt = []
        for tn, k in teile:
            d, p = x[0][k] - ref[0][k], x[1][k] - ref[1][k]
            q = math.sqrt(k.sum())
            txt.append(f"{tn} Log-Loss {d.mean():+.4f} ± {d.std(ddof=1) / q:.4f}, Punkte {p.mean():+.3f} ± {p.std(ddof=1) / q:.3f}")
        print(f"  {name:<15} " + " | ".join(txt))


if __name__ == "__main__":
    main()
