#!/usr/bin/env python3
"""Nachprüfung (Dezember 2026): Helfen die Wettquoten noch? Walk-Forward mit dem aktuellen Programm
(ohne FotMob, Tipp-Regel mit 2:1 = 1:2) an allen Spielen der 1. Bundesliga seit 2022/23 bis heute.
Jeder Spieltag nur mit Spielen vor dem ersten Anpfiff. Quoten: Marktdurchschnitt vom Freitag mit Über/Unter
von football-data.co.uk (daten/footballdata). Verglichen werden nur Spiele, für die Quoten vorliegen.

    python quoten_nachpruefung.py
"""
import math
import multiprocessing as mp
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bundesliga_tipp as b  # noqa: E402
import opti_test as ot  # noqa: E402
import verbesserung_test as v  # noqa: E402

AUSWAHL, PRUEFUNG = (2022, 2023, 2024), (2025, 2026)


def tag_rechnen(i):
    day = ot.G["days"][i]
    model = b.DixonColes(b.XI_GRID[0], b.REG_GRID[0], b.WXG_GRID[0]).fit(ot.G["ms"], day[0].kickoff, ot.G["feats"])
    return i, [(m.season, m.matchday, *model.expected_goals(m), model.rho, m.hg, m.ag) for m in day]


def main():
    ot.PRUEFUNG = PRUEFUNG
    ot.setup()
    ms = [m for day in ot.G["days"] for m in day]
    cache = b.DATA_DIR / "nachpruefung_zeilen.pkl"
    alt = pickle.loads(cache.read_bytes()) if cache.exists() else {}
    if alt.get("ids") != [m.id for m in ms]:
        print(f"Rechne {len(ot.G['days'])} Spieltage neu …", flush=True)
        res = {}
        with mp.get_context("fork").Pool(4) as pool:
            for i, rows in pool.imap_unordered(tag_rechnen, range(len(ot.G["days"]))):
                res[i] = rows
        rows = [r for i in range(len(ot.G["days"])) for r in res[i]]
        cache.write_bytes(pickle.dumps({"ids": [m.id for m in ms], "rows": rows}))
    else:
        rows = alt["rows"]
    fd = v.fd_laden(ot.G["ms"])
    markt = []
    for m in ms:
        r, mt = fd.get(m.id), None
        if r:
            mk = v.markt_lesen(r, "Avg", "Avg", None, "")
            if mk:
                mt = v.markt_tore(mk)
        markt.append(mt)
    hat = np.array([x is not None for x in markt])
    saison = np.array([m.season for m in ms])
    erg = [(m.hg, m.ag) for m in ms]
    o = np.array([0 if h > a else 1 if h == a else 2 for h, a in erg])
    tag = [(m.season, m.matchday) for m in ms]
    print(f"{len(ms)} Spiele, davon {hat.sum()} mit Quoten; je Saison: "
          + ", ".join(f"{s}/{(s + 1) % 100:02d} {int(((saison == s) & hat).sum())}/{int((saison == s).sum())}" for s in sorted(set(saison))))

    def bewerten(w):
        lm = []
        for (s, md, lam, mu, rho, hg, ag), mk in zip(rows, markt):
            if mk is not None and w > 0:
                lam = math.exp((1 - w) * math.log(lam) + w * math.log(mk[0]))
                mu = math.exp((1 - w) * math.log(mu) + w * math.log(mk[1]))
            lm.append((lam, mu, rho))
        mats = [v.matrix(lam, mu, rho) for lam, mu, rho in lm]
        ll = np.array([-math.log(max(mt[v.MASKS[k]].sum(), 1e-12)) for mt, k in zip(mats, o)])
        tm = [v.matrix(lam, mu, rho, draw_f=b.TIPP_REMIS) for lam, mu, rho in lm]
        preds = [v.tipp_heuristik(tm[i], lam, mu, b.TIPP_NAEHE, b.TIPP_SPREIZUNG) for i, (lam, mu, _) in enumerate(lm)]
        tage = {}
        for i, t in enumerate(tag):
            tage.setdefault(t, []).append(preds[i])
        for d in tage.values():
            b.begrenze_tipps(d)
        pk = np.array([v.punkte(p["tipp"][0], p["tipp"][1], h, a) for p, (h, a) in zip(preds, erg)])
        return ll, pk

    ws = (0.0, 0.25, 0.5, 0.75, 1.0)
    res = {w: bewerten(w) for w in ws}
    ll0, pk0 = res[0.0]
    teile = (("Auswahl 2022/23–2024/25", np.isin(saison, AUSWAHL) & hat), ("Prüfung 2025/26–2026/27", np.isin(saison, PRUEFUNG) & hat),
             ("nur 2025/26", (saison == 2025) & hat), ("nur 2026/27 (laufend)", (saison == 2026) & hat), ("alle", hat))
    print("\nLog-Loss 1X2 (kleiner ist besser) und Unterschied zum Modell allein ± Standardfehler; Punkte je Spiel (4/3/2)")
    for name, mk in teile:
        print(f"\n  {name}: {int(mk.sum())} Spiele")
        for w in ws:
            ll, pk = res[w]
            d = ll[mk] - ll0[mk]
            dp = pk[mk] - pk0[mk]
            se = d.std(ddof=1) / math.sqrt(mk.sum()) if w > 0 else 0.0
            sep = dp.std(ddof=1) / math.sqrt(mk.sum()) if w > 0 else 0.0
            print(f"    Markt {w:>4.0%}: Log-Loss {ll[mk].mean():.4f} ({d.mean():+.4f} ± {se:.4f}) | Punkte {pk[mk].mean():.3f} "
                  f"({dp.mean():+.3f} ± {sep:.3f}) | exakt {np.mean(pk[mk] == 4):.1%} Tendenz {np.mean(pk[mk] >= 2):.1%}")
    print("\n  je Saison, Log-Loss Modell → Mischung 50 % → Markt:")
    for s in sorted(set(saison)):
        mk = (saison == s) & hat
        print(f"    {s}/{(s + 1) % 100:02d} ({int(mk.sum())}): {ll0[mk].mean():.4f} → {res[0.5][0][mk].mean():.4f} → {res[1.0][0][mk].mean():.4f}")
    pickle.dump({"ws": ws, "ll": {w: res[w][0] for w in ws}, "pk": {w: res[w][1] for w in ws}, "saison": saison, "hat": hat},
                open(b.DATA_DIR / "quoten_nachpruefung.pkl", "wb"))


if __name__ == "__main__":
    main()
