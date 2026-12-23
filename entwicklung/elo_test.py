#!/usr/bin/env python3
"""Tippt ein Elo-Modell (elo_modell.py) besser? Allein und gemischt mit dem jetzigen Modell und dem Wettmarkt.
Walk-Forward seit 2022/23, jeder Spieltag mit dem Stand vor dem ersten Anpfiff. Einstellungen und Mischungen
gewählt auf 2022/23–2024/25 (Log-Loss), geprüft auf 2025/26 + 2026/27.
Vorher quoten_nachpruefung.py laufen lassen; Ergebnis-CSVs seit 2010/11 nach daten/elo/ legen.

    python elo_test.py
"""
import itertools
import math
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bundesliga_tipp as b  # noqa: E402
import elo_modell as elo  # noqa: E402
import opti_test as ot  # noqa: E402
import verbesserung_test as v  # noqa: E402

G = v.G
FAK = np.array([math.factorial(k) for k in G], float)


def matrizen(L, rho, sch=b.SCHAERFE, df=b.DRAW_FAKTOR):
    """wie verbesserung_test.matrix, für alle Spiele zugleich; L = log-Tore (n, 2)"""
    lam, mu = np.exp(L[:, :1]), np.exp(L[:, 1:])
    M = (np.exp(-lam) * lam ** G / FAK)[:, :, None] * (np.exp(-mu) * mu ** G / FAK)[:, None, :]
    l, m = lam[:, 0], mu[:, 0]
    r = rho * b.RHO_GEWICHT
    M[:, 0, 0] *= 1 - l * m * r; M[:, 0, 1] *= 1 + l * r; M[:, 1, 0] *= 1 + m * r; M[:, 1, 1] *= 1 - r
    M = np.clip(M, 0, None)
    M[:, G, G] *= df
    M /= M.sum((1, 2), keepdims=True)
    p = np.stack([M[:, k].sum(1) for k in v.MASKS], 1)
    q = p ** sch
    q /= q.sum(1, keepdims=True)
    for i, k in enumerate(v.MASKS):
        M[:, k] *= (q[:, i] / p[:, i])[:, None]
    return M, q


def main():
    ot.setup()
    ms = [m for day in ot.G["days"] for m in day]
    z = pickle.loads((b.DATA_DIR / "nachpruefung_zeilen.pkl").read_bytes())
    assert z["ids"] == [m.id for m in ms], "erst quoten_nachpruefung.py laufen lassen"
    fd = v.fd_laden(ot.G["ms"])
    rho = np.array([r[4] for r in z["rows"]])
    DC = np.log([[r[2], r[3]] for r in z["rows"]])
    mk = [v.markt_lesen(fd[m.id], "Avg", "Avg", None, "") if m.id in fd else None for m in ms]
    hat = np.array([x is not None for x in mk])
    MA = np.array([np.log(v.markt_tore(x)) if x else [np.nan, np.nan] for x in mk])
    MA = np.where(hat[:, None], MA, DC)
    s = np.array([m.season for m in ms])
    aus, pr = np.isin(s, (2022, 2023, 2024)) & hat, np.isin(s, (2025, 2026)) & hat
    o = np.array([0 if m.hg > m.ag else 1 if m.hg == m.ag else 2 for m in ms])
    print(f"{int(aus.sum())} Spiele Auswahl, {int(pr.sum())} Prüfung (davon {int((s == 2026)[hat].sum())} laufende Saison)")

    # Elo-Prognosen
    sp, zp, i = elo.laden(), [], 0
    for day in ot.G["days"]:
        r0 = [fd[m.id] for m in day]
        zp.append((min(m.kickoff for m in day).date(), [(r["HomeTeam"], r["AwayTeam"]) for r in r0], day[0].season))
    assert all(a[0] <= c[0] for a, c in zip(zp, zp[1:]))

    def elo_tore(**kw):
        return np.log([x for t in elo.lauf(sp, zp, **kw)[0] for x in t])

    def ll(L, **kw):
        return -np.log(np.maximum(matrizen(L, rho, **kw)[1][np.arange(len(ms)), o], 1e-12))

    print("\n1) Einstellungen des Elo-Modells (allein, Log-Loss Auswahl | Prüfung), beste fünf nach Auswahl")
    res = []
    for K, g, rk, H in itertools.product((10, 15, 20, 30, 40), (False, True), (0.0, 0.15, 0.3), (50, 80)):
        L = elo_tore(K=K, G=g, rueck=rk, H=H)
        for sch in (0.9, 1.0, 1.1, 1.2, 1.3):
            x = ll(L, sch=sch)
            res.append((x[aus].mean(), x[pr].mean(), dict(K=K, G=g, rueck=rk, H=H), sch, L))
    res.sort(key=lambda t: t[0])
    for a, p, kw, sch, _ in res[:5]:
        print(f"  {a:.4f} | {p:.4f}  {kw} Schärfe {sch}")
    print(f"  Spanne über alle {len(res)}: Auswahl {res[0][0]:.4f}–{res[-1][0]:.4f}")
    sch_elo = res[0][3]
    EL = res[0][4]
    print(f"  Korrelation der erwarteten Tordifferenz: Elo~Modell {np.corrcoef(EL[:, 0] - EL[:, 1], DC[:, 0] - DC[:, 1])[0, 1]:.2f}, "
          f"Elo~Markt {np.corrcoef(EL[hat, 0] - EL[hat, 1], MA[hat, 0] - MA[hat, 1])[0, 1]:.2f}")

    def werte(we, wd, wm, sch=b.SCHAERFE):
        L = we * EL + wd * DC + wm * MA
        M, q = matrizen(L, rho, sch=sch)
        T, _ = matrizen(L, rho, sch=sch, df=b.TIPP_REMIS)
        preds, tage = [], {}
        for m, t, (a, c) in zip(ms, T, np.exp(L)):
            p = v.tipp_heuristik(t, a, c, b.TIPP_NAEHE, b.TIPP_SPREIZUNG)
            preds.append(p); tage.setdefault((m.season, m.matchday), []).append(p)
        for t in tage.values():
            b.begrenze_tipps(t)
        return -np.log(q[np.arange(len(ms)), o]), np.array([v.punkte(*p["tipp"], m.hg, m.ag) for p, m in zip(preds, ms)])

    # Mischungen im 10-%-Raster nach Auswahl
    raster = [(e / 10, d / 10, (10 - e - d) / 10) for e in range(11) for d in range(11 - e)]
    R = {w: ll(w[0] * EL + w[1] * DC + w[2] * MA) for w in raster}
    best = lambda f: min((w for w in raster if f(w)), key=lambda w: R[w][aus].mean())
    ohne, mit, fest = best(lambda w: w[2] == 0), best(lambda w: True), best(lambda w: w[2] == 0.5)
    ref = werte(0, 0.5, 0.5)

    def zeile(name, w, sch=b.SCHAERFE):
        L, P = werte(*w, sch=sch)
        t = f"  {name:<44}"
        for k in (aus, pr):
            d, p, q = L[k] - ref[0][k], P[k] - ref[1][k], math.sqrt(k.sum())
            t += (f"| LL {L[k].mean():.4f} ({d.mean():+.4f} ± {d.std(ddof=1) / q:.4f}) Tend {np.mean(P[k] >= 2):.1%} exakt {np.mean(P[k] == 4):.1%} "
                  f"Pkt {P[k].mean():.3f} ({p.mean():+.3f} ± {p.std(ddof=1) / q:.3f}) ")
        print(t)
    print("\n2) Vergleich, Differenzen zum heutigen Stand (Modell 50 % + Markt 50 %); Auswahl | Prüfung")
    zeile("heute: Modell 50, Markt 50", (0, .5, .5))
    zeile("Elo allein", (1, 0, 0), sch_elo)
    zeile("Modell allein", (0, 1, 0))
    zeile("Markt allein", (0, 0, 1))
    zeile("Elo 50, Modell 50", (.5, .5, 0))
    zeile("Elo 50, Markt 50", (.5, 0, .5))
    zeile("je ein Drittel", (1 / 3, 1 / 3, 1 / 3))
    zeile("Elo 25, Modell 25, Markt 50", (.25, .25, .5))
    n = lambda w: f"Elo {w[0]:.0%}, Modell {w[1]:.0%}, Markt {w[2]:.0%}"
    print("  beste Mischung nach Auswahl:")
    zeile("ohne Markt: " + n(ohne), ohne)
    zeile("Markt fest 50: " + n(fest), fest)
    zeile("frei: " + n(mit), mit)
    print("\n3) je Saison, Log-Loss: Elo / Modell / Elo+Modell / heute / Elo 25+Modell 25+Markt 50")
    X = [ll(EL, sch=sch_elo), R[(0, 1, 0)], R[(.5, .5, 0)], R[(0, .5, .5)], ll(.25 * EL + .25 * DC + .5 * MA)]
    for y in sorted(set(s)):
        k = (s == y) & hat
        print(f"  {y}/{(y + 1) % 100:02d} ({int(k.sum())}): " + " / ".join(f"{x[k].mean():.4f}" for x in X))


if __name__ == "__main__":
    main()
