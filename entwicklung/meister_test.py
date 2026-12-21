#!/usr/bin/env python3
"""Test der Meister-Simulation an vergangenen Saisons (1. Bundesliga).

Zu mehreren Zeitpunkten je Saison wird alles nach diesem Zeitpunkt „vergessen“ (Spiele gelten als
nicht gespielt), das Modell neu gelernt und die Restsaison simuliert. Verglichen wird mit dem
tatsächlichen Endstand. Vergleich: gleiche Stärke für alle (nur Tabelle + Zufall).

    python meister_test.py
"""
import dataclasses
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bundesliga_tipp as b  # noqa: E402

SAISONS = (2022, 2023, 2024, 2025)
NACH_SPIELTAG = (6, 10, 14, 17, 21, 25, 29)
N = 4000
VARIANTEN = [("Modell, Poisson", "poisson", 0.0), ("Modell, Ergebnismatrix", "matrix", 0.0),
             ("Modell + Streuung 0,05", "poisson", 0.05), ("Modell + Streuung 0,10", "poisson", 0.10),
             ("Modell + Streuung 0,15", "poisson", 0.15), ("Modell + Streuung 0,20", "poisson", 0.20)]


class Gleich:
    """Vergleich: alle Teams gleich stark, nur Heimvorteil (Ligaschnitt)."""
    def __init__(self, lam, mu):
        self.lm = (lam, mu)

    def expected_goals(self, m):
        return self.lm


def endstand(ms):
    T = sorted({m.home_id for m in ms} | {m.away_id for m in ms})
    ix = {t: i for i, t in enumerate(T)}
    p, d, f = np.zeros(len(T)), np.zeros(len(T)), np.zeros(len(T))
    for m in ms:
        h, a = ix[m.home_id], ix[m.away_id]
        p[h] += 3 if m.hg > m.ag else 1 if m.hg == m.ag else 0
        p[a] += 3 if m.ag > m.hg else 1 if m.hg == m.ag else 0
        d[h] += m.hg - m.ag; d[a] += m.ag - m.hg; f[h] += m.hg; f[a] += m.ag
    order = np.argsort(-(p * 1e6 + (d + 500) * 1e3 + f))
    rank = np.empty(len(T), int); rank[order] = np.arange(len(T))
    return T, p, rank


def main():
    now = datetime.now(timezone.utc)
    b.SEASONS_BACK = 5
    alle = b.load_matches(now, True)
    st = b.load_stats(alle, now, True)
    params = b._load("parameter.json", dict(b.DEFAULT_PARAMS))
    print(f"Parameter: xi={params['xi']} reg={params['reg']} xG-Gewicht={params['wxg']}")
    res = {name: {"title_ll": [], "title_brier": [], "pts_se": [], "top4_brier": [], "ab_brier": [], "p_champ": []}
           for name in [v[0] for v in VARIANTEN] + ["Gleich stark (nur Tabelle)"]}
    pts_extra = []
    cal = []   # (p, eingetreten) für Meisterchancen der besten Variante je Team
    cal_ab = []  # (p, eingetreten) für den direkten Abstieg (Platz 17/18)
    for season in SAISONS:
        ms_s = [m for m in alle if m.league == "bl1" and m.season == season]
        T, final_pts, final_rank = endstand(ms_s)
        champ = int(np.argmin(final_rank))
        for k in NACH_SPIELTAG:
            t = min(m.kickoff for m in ms_s if m.matchday == k + 1)
            cut = [m if m.kickoff < t else dataclasses.replace(m, finished=False, hg=None, ag=None) for m in alle]
            feats = b.Features(cut, st)
            model = b.DixonColes(params["xi"], params["reg"], params["wxg"]).fit(cut, t, feats)
            done = [m for m in cut if m.league == "bl1" and m.season == season and m.finished]
            hg = np.mean([m.hg for m in done]); ag = np.mean([m.ag for m in done])
            variants = [(name, model, meth, sig) for name, meth, sig in VARIANTEN] + \
                       [("Gleich stark (nur Tabelle)", Gleich(hg, ag), "poisson", 0.0)]
            for name, mod, meth, sig in variants:
                sim = b.simuliere_saison(mod, cut, season, n=N, sigma=sig, seed=k, methode=meth)
                assert sim["team_ids"] == T
                pp = sim["platz_p"]
                pm = np.clip(pp[:, 0], 1e-4, 1)
                r = res[name]
                r["title_ll"].append(-math.log(pm[champ]))
                r["title_brier"].append(float(((pp[:, 0] - (np.arange(len(T)) == champ)) ** 2).sum()))
                r["pts_se"] += list((sim["erw_punkte"] - final_pts) ** 2)
                top4 = pp[:, :4].sum(1); ab = pp[:, 16:].sum(1)
                r["top4_brier"].append(float(((top4 - (final_rank < 4)) ** 2).mean()))
                r["ab_brier"].append(float(((ab - (final_rank >= 16)) ** 2).mean()))
                r["p_champ"].append((season, k, float(pp[champ, 0])))
                if name == "Modell + Streuung 0,10":
                    cal += [(float(pp[i, 0]), i == champ) for i in range(len(T))]
                if name == "Modell + Streuung 0,05":
                    cal_ab += [(float(ab[i]), bool(final_rank[i] >= 16)) for i in range(len(T))]
            # Vergleich Punkte: Hochrechnung Punkte pro Spiel
            sp = np.zeros(len(T)); cp = np.zeros(len(T)); ix = {tt: i for i, tt in enumerate(T)}
            for m in done:
                for tid, g1, g2 in ((m.home_id, m.hg, m.ag), (m.away_id, m.ag, m.hg)):
                    sp[ix[tid]] += 1; cp[ix[tid]] += 3 if g1 > g2 else 1 if g1 == g2 else 0
            pts_extra += list((cp / sp * 34 - final_pts) ** 2)
            print(f"  {season}/{(season + 1) % 100:02d} nach {k:>2}. Spieltag: Meister-Chance des echten Meisters "
                  + ", ".join(f"{n.split(',')[0][:6]}{'' if 'Streuung' not in n else n[-4:]} {res[n]['p_champ'][-1][2]:.0%}"
                              for n in ("Modell, Poisson", "Modell + Streuung 0,10", "Gleich stark (nur Tabelle)")), flush=True)
    print(f"\n{len(SAISONS)} Saisons × {len(NACH_SPIELTAG)} Zeitpunkte, Meister: "
          + ", ".join(f"{s}/{(s + 1) % 100:02d}" for s in SAISONS))
    print("Variante                      | Meister Log-Loss | Meister Brier | Endpunkte RMSE | Top-4 Brier | Abstieg Brier")
    for name, r in res.items():
        print(f"  {name:<28}| {np.mean(r['title_ll']):.3f}            | {np.mean(r['title_brier']):.4f}        | "
              f"{math.sqrt(np.mean(r['pts_se'])):.2f}           | {np.mean(r['top4_brier']):.4f}      | {np.mean(r['ab_brier']):.4f}")
    print(f"  Hochrechnung Punkte/Spiel     |                  |               | {math.sqrt(np.mean(pts_extra)):.2f}")
    print("\nKalibrierung der Meisterchancen (Streuung 0,10, alle Teams und Zeitpunkte):")
    c = np.array(cal)
    for lo, hi in ((0, .02), (.02, .1), (.1, .3), (.3, .6), (.6, .9), (.9, 1.01)):
        mk = (c[:, 0] >= lo) & (c[:, 0] < hi)
        if mk.sum():
            print(f"  {lo:>4.0%}–{min(hi, 1):<4.0%}: n={int(mk.sum()):>4}  vorhergesagt Ø {c[mk, 0].mean():.1%}  Meister geworden {c[mk, 1].mean():.1%}")
    kalibrierung_abstieg(cal_ab)


def kalibrierung_abstieg(cal_ab):
    c = np.array(cal_ab)
    print("\nKalibrierung der Abstiegschancen (Platz 17/18, Streuung 0,05 wie im Programm):")
    for lo, hi in ((0, .02), (.02, .1), (.1, .3), (.3, .6), (.6, .9), (.9, 1.01)):
        mk = (c[:, 0] >= lo) & (c[:, 0] < hi)
        if mk.sum():
            print(f"  {lo:>4.0%}–{min(hi, 1):<4.0%}: n={int(mk.sum()):>4}  vorhergesagt Ø {c[mk, 0].mean():.1%}  abgestiegen {c[mk, 1].mean():.1%}")


if __name__ == "__main__":
    main()
