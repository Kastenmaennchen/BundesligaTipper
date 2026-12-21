#!/usr/bin/env python3
"""Wie realistisch ist die simulierte Platzverteilung? Test an den Saisons 2022/23 bis 2025/26.

An mehreren Zeitpunkten je Saison wird alles Spätere „vergessen“, das Modell neu gelernt und die
Restsaison simuliert. Bewertet wird die ganze Verteilung über die Plätze 1–18 gegen den echten
Endstand:
  RPS   Ranked Probability Score über die Plätze (kleiner ist besser; bestraft auch knapp daneben)
  LL    −log Wahrscheinlichkeit des tatsächlichen Platzes
  dazu Brier für Meister, Top 4 und Abstieg (17/18) und die Kalibrierung.

Varianten der Simulation (alle mit demselben gelernten Modell, sofern nicht anders angegeben):
  Streuung σ der Teamstärke je Durchlauf (bisher 0,05)
  Spreizung k: Abstand der erwarteten Tore vom Ligaschnitt × k (k > 1 gleicht die Glättung der
               Teamstärken beim Lernen aus, die für Einzelspiele gut ist, sich über eine Saison aber aufsummiert)
  reg 1,5 / 1,0: Modell mit schwächerer Glättung neu gelernt

    python platz_test.py
"""
import dataclasses
import math
import multiprocessing as mp
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bundesliga_tipp as b  # noqa: E402

SAISONS = (2022, 2023, 2024, 2025)
NACH_SPIELTAG = (6, 10, 12, 14, 17, 21, 25, 29)
N = 4000
G = {}


class Fest:
    """Erwartete Tore aus einer festen Tabelle (vorab berechnet), optional gespreizt."""
    def __init__(self, eg, k=1.0):
        self.eg = eg
        lh = np.mean([math.log(v[0]) for v in eg.values()])
        la = np.mean([math.log(v[1]) for v in eg.values()])
        self.c, self.k = (lh, la), k

    def expected_goals(self, m):
        lam, mu = self.eg[m.id]
        if self.k == 1.0:
            return lam, mu
        return (math.exp(self.c[0] + self.k * (math.log(lam) - self.c[0])),
                math.exp(self.c[1] + self.k * (math.log(mu) - self.c[1])))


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


def setup():
    now = datetime.now(timezone.utc)
    b.SEASONS_BACK = 5
    G["alle"] = b.load_matches(now, True)
    G["st"] = b.load_stats(G["alle"], now, True)


KONFIG = {3.0: dict(reg=3.0), 1.5: dict(reg=1.5), 1.0: dict(reg=1.0),
          "vors0.5": dict(vors=0.5), "vors0.25": dict(vors=0.25), "wxg0.25": dict(wxg=0.25), "wxg0": dict(wxg=0.0),
          "vors0.5wxg0.25": dict(vors=0.5, wxg=0.25), "wxg0reg1.5": dict(wxg=0.0, reg=1.5),
          "wxg0vors0.5": dict(wxg=0.0, vors=0.5)}


def lernen(job):
    """Modell zum Zeitpunkt lernen und die erwarteten Tore aller offenen Spiele der Saison speichern."""
    cfg, season, k = job
    c = KONFIG[cfg]
    reg = c.get("reg", 3.0)
    b.VORSAISON_GEWICHT = c.get("vors", 1.0)
    G["feats_cache"] = None
    alle = G["alle"]
    ms_s = [m for m in alle if m.league == "bl1" and m.season == season]
    t = min(m.kickoff for m in ms_s if m.matchday == k + 1)
    cut = [m if m.kickoff < t else dataclasses.replace(m, finished=False, hg=None, ag=None) for m in alle]
    feats = b.Features(cut, G["st"])
    model = b.DixonColes(b.XI_GRID[0], reg, c.get("wxg", b.WXG_GRID[0])).fit(cut, t, feats)
    rest = [m for m in cut if m.league == "bl1" and m.season == season and not m.finished]
    return job, {m.id: model.expected_goals(m) for m in rest}


def bewerten(sim, T, rank, final_pts):
    pp = sim["platz_p"]
    n = len(T)
    o = np.zeros_like(pp); o[np.arange(n), rank] = 1
    rps = (((np.cumsum(pp, 1) - np.cumsum(o, 1)) ** 2)[:, :-1].sum(1) / (n - 1))
    ll = -np.log(np.clip(pp[np.arange(n), rank], 1e-4, 1))
    champ = int(np.argmin(rank))
    return {"rps": rps, "ll": ll,
            "meister": float(((pp[:, 0] - (np.arange(n) == champ)) ** 2).sum()),
            "top4": float(((pp[:, :4].sum(1) - (rank < 4)) ** 2).mean()),
            "abstieg": float(((pp[:, 16:].sum(1) - (rank >= 16)) ** 2).mean()),
            "pts_se": (sim["erw_punkte"] - final_pts) ** 2,
            "ab_cal": list(zip(pp[:, 16:].sum(1), rank >= 16)),
            "m_cal": list(zip(pp[:, 0], np.arange(n) == champ))}


def main():
    setup()
    cache = b.DATA_DIR / "platz_modelle.pkl"
    eg = pickle.loads(cache.read_bytes()) if cache.exists() else {}
    jobs = [(cfg, s, k) for cfg in KONFIG for s in SAISONS for k in NACH_SPIELTAG if (cfg, s, k) not in eg]
    if jobs:
        print(f"Lerne {len(jobs)} Modelle …", flush=True)
        with mp.get_context("fork").Pool(4) as pool:
            for job, d in pool.imap_unordered(lernen, jobs):
                eg[job] = d
        cache.write_bytes(pickle.dumps(eg))
    varianten = [("bisher: σ 0,05", 3.0, 0.05, 1.0), ("σ 0", 3.0, 0.0, 1.0)] + \
                [(f"Spreizung {k} (σ 0,05)", 3.0, 0.05, k) for k in (1.1, 1.2, 1.3, 1.4)] + \
                [(f"Spreizung {k} (σ 0)", 3.0, 0.0, k) for k in (1.2, 1.3)] + \
                [("reg 1,5 (σ 0,05)", 1.5, 0.05, 1.0), ("reg 1,0 (σ 0,05)", 1.0, 0.05, 1.0),
                 ("reg 1,0 + Spreizung 1,2 (σ 0,05)", 1.0, 0.05, 1.2),
                 ("Vorsaisons ×0,5", "vors0.5", 0.05, 1.0), ("Vorsaisons ×0,25", "vors0.25", 0.05, 1.0),
                 ("xG-Anteil 25 %", "wxg0.25", 0.05, 1.0), ("nur Tore (xG 0 %)", "wxg0", 0.05, 1.0),
                 ("Vorsaisons ×0,5 + xG 25 %", "vors0.5wxg0.25", 0.05, 1.0),
                 ("nur Tore, σ 0", "wxg0", 0.0, 1.0), ("nur Tore, σ 0,10", "wxg0", 0.10, 1.0),
                 ("nur Tore, reg 1,5", "wxg0reg1.5", 0.05, 1.0), ("nur Tore, Vorsaisons ×0,5", "wxg0vors0.5", 0.05, 1.0),
                 ("nur Tore, Spreizung 1,1", "wxg0", 0.05, 1.1)]
    res = {}
    for name, reg, sig, kk in varianten:
        r = {"rps": [], "ll": [], "meister": [], "top4": [], "abstieg": [], "pts_se": [], "saison": [], "ab_cal": [], "m_cal": []}
        for s in SAISONS:
            ms_s = [m for m in G["alle"] if m.league == "bl1" and m.season == s]
            T, final_pts, rank = endstand(ms_s)
            for k in NACH_SPIELTAG:
                t = min(m.kickoff for m in ms_s if m.matchday == k + 1)
                cut = [m if m.kickoff < t else dataclasses.replace(m, finished=False, hg=None, ag=None) for m in G["alle"]]
                sim = b.simuliere_saison(Fest(eg[(reg, s, k)], kk), cut, s, n=N, sigma=sig, seed=k)
                assert sim["team_ids"] == T
                e = bewerten(sim, T, rank, final_pts)
                r["rps"] += list(e["rps"]); r["ll"] += list(e["ll"]); r["pts_se"] += list(e["pts_se"])
                r["saison"] += [s] * len(T)
                for key in ("meister", "top4", "abstieg"):
                    r[key].append(e[key])
                r["ab_cal"] += e["ab_cal"]; r["m_cal"] += e["m_cal"]
        res[name] = {k2: np.array(v) for k2, v in r.items()}
    ref = res["bisher: σ 0,05"]
    print(f"\n{len(SAISONS)} Saisons × {len(NACH_SPIELTAG)} Zeitpunkte × 18 Teams; Differenz zu bisher (± Standardfehler)")
    print(f"  {'Variante':<36}| RPS Plätze          | LL Platz            | Meister | Top 4  | Abstieg | Punkte RMSE | RPS je Saison 22 23 24 25")
    for name, r in res.items():
        d = r["rps"] - ref["rps"]; dl = r["ll"] - ref["ll"]
        per = " ".join(f"{(r['rps'][r['saison'] == s] - ref['rps'][ref['saison'] == s]).mean() * 1000:+.1f}" for s in SAISONS)
        print(f"  {name:<36}| {r['rps'].mean():.4f} ({d.mean():+.4f}±{d.std(ddof=1) / math.sqrt(len(d)):.4f}) | "
              f"{r['ll'].mean():.3f} ({dl.mean():+.3f}±{dl.std(ddof=1) / math.sqrt(len(dl)):.3f}) | "
              f"{r['meister'].mean():.3f}   | {r['top4'].mean():.4f} | {r['abstieg'].mean():.4f}  | {math.sqrt(r['pts_se'].mean()):.2f}        | {per} (‰)")
    for name in ("bisher: σ 0,05", "nur Tore (xG 0 %)", min(res, key=lambda n: res[n]["rps"].mean())):
        print(f"\nKalibrierung {name}:")
        for lab, key in (("Abstieg", "ab_cal"), ("Meister", "m_cal")):
            c = np.array(res[name][key], float)
            zeilen = []
            for lo, hi in ((0, .02), (.02, .1), (.1, .3), (.3, .6), (.6, .9), (.9, 1.01)):
                mk = (c[:, 0] >= lo) & (c[:, 0] < hi)
                if mk.sum():
                    zeilen.append(f"{lo:.0%}–{min(hi, 1):.0%}: {c[mk, 0].mean():.0%}→{c[mk, 1].mean():.0%} (n={int(mk.sum())})")
            print(f"  {lab}: " + " | ".join(zeilen))
    pickle.dump({n: {k: v for k, v in r.items() if k in ("rps", "ll")} for n, r in res.items()},
                open(b.DATA_DIR / "platz_test.pkl", "wb"))


if __name__ == "__main__":
    main()
