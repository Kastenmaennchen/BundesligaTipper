#!/usr/bin/env python3
"""Was ändert die Tipprunden-Regel „höchstens 6 gleiche Ergebnisse je Spieltag, 2:1 und 1:2 zählen gleich“?
Vergleich mit der früheren Zählung (nur exakt gleiche Ergebnisse) auf denselben Walk-Forward-Prognosen
wie verbesserung_test.py (Mischung mit Markt 50 %, Kalibrierung wie im Programm), 2022/23 bis heute.

    python regel_test.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bundesliga_tipp as b  # noqa: E402
import verbesserung_test as v  # noqa: E402


def alt_begrenzen(preds, max_gleich=6):
    """frühere Zählung: 2:1 und 1:2 getrennt"""
    while True:
        count = {}
        for p in preds:
            count[tuple(p["tipp"])] = count.get(tuple(p["tipp"]), 0) + 1
        over = [k for k, c in count.items() if c > max_gleich]
        if not over:
            return
        best = None
        for p in preds:
            if tuple(p["tipp"]) not in over:
                continue
            cur = next((c[2] for c in p["tipp_kandidaten"] if [c[0], c[1]] == p["tipp"]), None)
            for a, c2, q in p["tipp_kandidaten"]:
                if [a, c2] != p["tipp"] and count.get((a, c2), 0) < max_gleich:
                    loss = (cur if cur is not None else q) - q
                    if best is None or loss < best[0]:
                        best = (loss, p, [a, c2])
                    break
        if best is None:
            return
        best[1]["tipp"] = best[2]


def main():
    d = v.Daten()
    lm = d.mischen(d.markt(*v.AKTUELL), 0.5)
    k2 = dict(draw_f=b.TIPP_REMIS)
    tmats = [v.matrix(lam, mu, rho, **k2) for lam, mu, rho in lm]
    ergebnisse = {}
    for name, regel in (("ohne Begrenzung", None), ("früher: exakt gleiche Ergebnisse", alt_begrenzen),
                        ("jetzt: 2:1 = 1:2", b.begrenze_tipps)):
        preds = [v.tipp_heuristik(tmats[i], lam, mu, b.TIPP_NAEHE, b.TIPP_SPREIZUNG) for i, (lam, mu, _) in enumerate(lm)]
        tage = {}
        for i, t in enumerate(d.tag):
            tage.setdefault(t, []).append(preds[i])
        if regel:
            for tag in tage.values():
                regel(tag)
        pk = np.array([v.punkte(p["tipp"][0], p["tipp"][1], h, a) for p, (h, a) in zip(preds, d.erg)])
        maxgleich = max(max(sum(1 for p in tag if b.tipp_schluessel(*p["tipp"]) == k) for k in
                            {b.tipp_schluessel(*p["tipp"]) for p in tag}) for tag in tage.values())
        ergebnisse[name] = pk
        print(f"  {name:<34} Punkte/Spiel {pk.mean():.3f} (Auswahl {pk[d.aus].mean():.3f}, Prüfung {pk[d.pr].mean():.3f}) "
              f"exakt {np.mean(pk == 4):.1%} Tendenz {np.mean(pk >= 2):.1%} | höchstens {maxgleich} gleiche je Spieltag (2:1 = 1:2)")
    dlt = ergebnisse["jetzt: 2:1 = 1:2"] - ergebnisse["früher: exakt gleiche Ergebnisse"]
    print(f"  Unterschied jetzt − früher: {dlt.mean():+.4f} ± {dlt.std(ddof=1) / np.sqrt(len(dlt)):.4f} Punkte je Spiel, "
          f"{int((dlt != 0).sum())} von {len(dlt)} Spielen mit anderem Ergebnis")


if __name__ == "__main__":
    main()
