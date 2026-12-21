#!/usr/bin/env python3
"""Optimierung des Modells an den Saisons 2022/23 bis heute (Walk-Forward: jeder Spieltag nur mit Daten
vor Anpfiff). Auswahl auf 2022/23–2024/25, Prüfung auf 2025/26 + 2026/27 (dort nicht ausgewählt).

Stufe 1 (Neulernen): Vorsaison-Gewicht, Gewicht der 2. Liga, Zeitgewichtung, Form-Glättung.
Stufe 2 (auf den gespeicherten erwarteten Toren): Mischung zweier Modelle, Unentschieden-Faktor,
Schärfe, Korrektur knapper Ergebnisse.

    python opti_test.py
"""
import itertools
import math
import multiprocessing as mp
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bundesliga_tipp as b  # noqa: E402

AUSWAHL = (2022, 2023, 2024)
PRUEFUNG = (2025, 2026)
G = {}


def setup():
    now = datetime.now(timezone.utc)
    b.SEASONS_BACK = 5
    ms = b.load_matches(now, True)
    st = b.load_stats(ms, now, True)
    G["ms"], G["feats"] = ms, b.Features(ms, st)
    days = {}
    for m in ms:
        if m.league == "bl1" and m.finished and m.season in AUSWAHL + PRUEFUNG:
            days.setdefault((m.season, m.matchday), []).append(m)
    G["days"] = [sorted(days[k], key=lambda m: m.kickoff) for k in sorted(days)]


def run(cfg):
    b.VORSAISON_GEWICHT = cfg.get("vorsaison", 1.0)
    b.LIGA2_GEWICHT = cfg.get("liga2", 1.0)
    G["feats"]._diff_cache.clear()
    out = []
    for day in G["days"]:
        model = b.DixonColes(cfg.get("xi", 0.0007), cfg.get("reg", 3.0), 0.5,
                             reg_gamma=cfg.get("reg_gamma", 2.0)).fit(G["ms"], day[0].kickoff, G["feats"])
        for m in day:
            lam, mu = model.expected_goals(m)
            out.append((m.season, m.matchday, lam, mu, model.rho, m.hg, m.ag))
    return cfg["name"], out


class Fest(b.DixonColes):
    def __init__(self, lam, mu, rho, rho_w, draw_f, sch):
        super().__init__(0, 0, 0, rho_w=rho_w, draw_f=draw_f)
        self.lm, self.rho, self.schaerfe, self.feats = (lam, mu), rho, sch, None

    def expected_goals(self, m):
        return self.lm

    def home_factor(self, team):
        return 1.0


DUMMY = type("M", (), {"home_id": 0, "away_id": 0, "league": "bl1"})()


def bewerte(rows, rho_w, draw_f, sch, mit_tipps=False):
    """Je Spiel: Saison, Log-Loss 1X2, (Tipp exakt, Tendenz, Punkte)."""
    res, by_day = [], {}
    for r in rows:
        by_day.setdefault(r[:2], []).append(r)
    for day in by_day.values():
        mods = [Fest(lam, mu, rho, rho_w, draw_f, sch) for _, _, lam, mu, rho, _, _ in day]
        mats = [md.score_matrix(DUMMY) for md in mods]
        if mit_tipps:
            preds = [md.predict(DUMMY) for md in mods]
            b.begrenze_tipps(preds)
        for k, (r, mat) in enumerate(zip(day, mats)):
            hg, ag = r[5], r[6]
            p = [np.tril(mat, -1).sum(), np.trace(mat), np.triu(mat, 1).sum()]
            o = 0 if hg > ag else 1 if hg == ag else 2
            row = [r[0], -math.log(max(p[o], 1e-12))]
            if mit_tipps:
                th, ta = preds[k]["tipp"]
                ex = th == hg and ta == ag
                tend = np.sign(th - ta) == np.sign(hg - ag)
                diff = (th - ta) == (hg - ag)
                row += [ex, tend, 4 if ex else 3 if diff and tend else 2 if tend else 0]
            res.append(row)
    return np.array(res, float)


def zeile(name, a, ref):
    aus, pr = np.isin(a[:, 0], AUSWAHL), np.isin(a[:, 0], PRUEFUNG)
    d = a[:, 1] - ref[:, 1]
    s = f"  {name:<44} Auswahl {a[aus, 1].mean():.4f} ({d[aus].mean():+.4f} ± {d[aus].std(ddof=1) / math.sqrt(aus.sum()):.4f}) | " \
        f"Prüfung {a[pr, 1].mean():.4f} ({d[pr].mean():+.4f} ± {d[pr].std(ddof=1) / math.sqrt(pr.sum()):.4f})"
    if a.shape[1] > 2:
        s += f" | exakt {a[aus, 2].mean():.1%}/{a[pr, 2].mean():.1%} Pkt {a[aus, 4].mean():.3f}/{a[pr, 4].mean():.3f}"
    return s


def main():
    setup()
    n_aus = sum(len(d) for d in G["days"] if d[0].season in AUSWAHL)
    print(f"Spiele: Auswahl {n_aus}, Prüfung {sum(len(d) for d in G['days']) - n_aus}")
    cache = b.DATA_DIR / "opti_modelle.pkl"
    runs = pickle.loads(cache.read_bytes()) if cache.exists() else {}
    cfgs = [dict(name="jetzt")] + \
           [dict(name=f"Vorsaison ×{v}", vorsaison=v) for v in (0.8, 0.6, 0.4)] + \
           [dict(name=f"2. Liga ×{v}", liga2=v) for v in (0.6, 0.3)] + \
           [dict(name=f"xi {x}", xi=x) for x in (0.0004, 0.0016, 0.0025)] + \
           [dict(name=f"reg {r}", reg=r) for r in (1.5, 5.0)] + \
           [dict(name=f"Form-Glättung {g}", reg_gamma=g) for g in (0.5, 8.0)] + \
           [dict(name="reg 1.5 + 2. Liga ×0.6", reg=1.5, liga2=0.6), dict(name="reg 1.0", reg=1.0),
            dict(name="reg 1.5 + xi 0.0004", reg=1.5, xi=0.0004),
            dict(name="reg 1.5 + 2. Liga ×0.6 + xi 0.0004", reg=1.5, liga2=0.6, xi=0.0004)]
    todo = [c for c in cfgs if c["name"] not in runs]
    if todo:
        with mp.get_context("fork").Pool(4) as p:
            for name, out in p.map(run, todo):
                runs[name] = out
        cache.write_bytes(pickle.dumps(runs))
    kal = (b.RHO_GEWICHT, b.DRAW_FAKTOR, b.SCHAERFE)
    ref = bewerte(runs["jetzt"], *kal, mit_tipps=True)
    print("\nStufe 1 – Neulernen (Kalibrierung wie im Programm); Log-Loss (Diff. zu jetzt ± SE)")
    for c in cfgs:
        print(zeile(c["name"], bewerte(runs[c["name"]], *kal, mit_tipps=True), ref))

    print("\nStufe 2 – Mischung zweier Modelle (Mittel der erwarteten Tore, geometrisch)")
    def misch(a, b2, w=0.5):
        return [(r1[0], r1[1], math.exp(w * math.log(r1[2]) + (1 - w) * math.log(r2[2])),
                 math.exp(w * math.log(r1[3]) + (1 - w) * math.log(r2[3])), (r1[4] + r2[4]) / 2, r1[5], r1[6])
                for r1, r2 in zip(a, b2)]
    for x in ("xi 0.0025", "xi 0.0016", "Vorsaison ×0.6"):
        print(zeile(f"jetzt + {x} gemischt", bewerte(misch(runs["jetzt"], runs[x]), *kal, mit_tipps=True), ref))

    print("\nStufe 3 – Kalibrierung (auf jetzt): rho-Gewicht, Unentschieden-Faktor, Schärfe – beste 8 nach Auswahl")
    grid = list(itertools.product((0.5, 1.0), (1.0, 1.05, 1.1, 1.15, 1.2), (1.0, 1.1, 1.2, 1.3, 1.4)))
    res = []
    for g in grid:
        a = bewerte(runs["jetzt"], *g)
        res.append((a[np.isin(a[:, 0], AUSWAHL), 1].mean(), g, a))
    res.sort(key=lambda t: t[0])
    for _, g, a in res[:8]:
        print(zeile(f"rho {g[0]} Remis {g[1]} Schärfe {g[2]}", a, ref))
    print(f"  (jetzt: rho {kal[0]} Remis {kal[1]} Schärfe {kal[2]})")


if __name__ == "__main__":
    main()
