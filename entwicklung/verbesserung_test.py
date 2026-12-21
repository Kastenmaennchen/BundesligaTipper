#!/usr/bin/env python3
"""Weitere Verbesserungen nach dem Einbau der Wettquoten – Test an 2022/23 bis heute (1. Bundesliga).
Modell-Prognosen wie in opti_test.py (Walk-Forward, daten/opti_modelle.pkl), Quoten von football-data.co.uk.
Auswahl auf 2022/23–2024/25, Prüfung auf 2025/26 + 2026/27.

  A  Quellen: Marktdurchschnitt / Pinnacle / Bet365, Freitags- oder Schlussquoten, mit asiatischem Handicap
  B  Kalibrierung (Korrektur knapper Ergebnisse, Unentschieden-Faktor, Schärfe) für die Mischung neu
  C  Ergebnisverteilung: Dixon-Coles / bivariate Poisson / negative Binomialverteilung
  D  Tipp-Regel neu: Nähe, Spreizung, Remis-Faktor, gleiche Tipps; dazu Tipp nach erwarteten Punkten
  E  Ruhetage und Europapokal (daten/wochenspiele.json aus europa_daten.py)

    python verbesserung_test.py [A B C D E]
"""
import csv
import itertools
import json
import math
import pickle
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import nbinom, poisson

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bundesliga_tipp as b  # noqa: E402
import opti_test as ot  # noqa: E402

FD = b.DATA_DIR / "footballdata"
G = np.arange(b.MAX_GOALS + 1)
DIFF = G[:, None] - G[None, :]
SUMME = G[:, None] + G[None, :]
MASKS = [DIFF > 0, DIFF == 0, DIFF < 0]
OU_PREFIX = {"PS": "P", "Avg": "Avg", "B365": "B365", "Max": "Max"}
AH_PREFIX = {"PS": "P", "Avg": "Avg", "B365": "B365", "Max": "Max"}


def _f(x):
    try:
        v = float(x)
        return v if v > 1.0 else None
    except (TypeError, ValueError):
        return None


def fd_laden(ms):
    """{match_id: Zeile der football-data-CSV}"""
    by_day = {}
    for m in ms:
        if m.league == "bl1":
            by_day.setdefault(m.kickoff.strftime("%Y-%m-%d"), []).append(m)
    out = {}
    for f in sorted(FD.glob("D1_*.csv")):
        for r in csv.DictReader(open(f, encoding="utf-8-sig")):
            try:
                d = datetime.strptime(r["Date"], "%d/%m/%Y").strftime("%Y-%m-%d")
            except (KeyError, ValueError):
                continue
            best = None
            for m in by_day.get(d, []):
                s = b._sim((m.home, m.home_full), r["HomeTeam"]) + b._sim((m.away, m.away_full), r["AwayTeam"])
                if best is None or s > best[0]:
                    best = (s, m)
            if best and best[0] >= 0.9:
                out[best[1].id] = r
    return out


def fair(t):
    inv = [1 / q for q in t]
    s = sum(inv)
    return [v / s for v in inv]


def ah_anteil(line, mat):
    """Anteil Heim-Gewinn an (Gewinn + Verlust) beim asiatischen Handicap `line` (Heim), Viertel-Linien geteilt."""
    teile = [line] if abs(line * 4) % 2 == 0 else [line - 0.25, line + 0.25]
    w = sum(mat[DIFF + L > 0].sum() for L in teile)
    lo = sum(mat[DIFF + L < 0].sum() for L in teile)
    return w / (w + lo) if w + lo > 0 else 0.5


def markt_lesen(r, k1, kou, kah, zeit):
    """Faire Markt-Wahrscheinlichkeiten aus einer CSV-Zeile; zeit "" = Freitag, "C" = Schluss."""
    t = tuple(_f(r.get(f"{k1}{zeit}{x}")) for x in "HDA")
    if not all(t) or not 0.98 < sum(1 / v for v in t) < 1.3:
        return None
    res = {"p": fair(t), "ou": None, "ah": None}
    if kou:
        p = OU_PREFIX[kou]
        o, u = _f(r.get(f"{p}{zeit}>2.5")), _f(r.get(f"{p}{zeit}<2.5"))
        if o and u:
            res["ou"] = (1 / o) / (1 / o + 1 / u)
    if kah:
        p = AH_PREFIX[kah]
        try:
            line = float(r.get("AHCh" if zeit == "C" else "AHh"))
        except (TypeError, ValueError):
            line = None
        h, a = _f(r.get(f"{p}{zeit}AHH")), _f(r.get(f"{p}{zeit}AHA"))
        if line is not None and h and a and 0.98 < 1 / h + 1 / a < 1.2:
            res["ah"] = (line, (1 / h) / (1 / h + 1 / a))
    return res


def markt_tore(mk, gew_ah=1.0):
    def fehler(x):
        lam, mu = np.exp(x)
        mat = np.outer(poisson.pmf(G, lam), poisson.pmf(G, mu))
        p = np.array([mat[k].sum() for k in MASKS])
        f = float(np.sum((p - np.array(mk["p"])) ** 2))
        if mk["ou"] is not None:
            f += float((mat[SUMME > 2].sum() - mk["ou"]) ** 2)
        if mk["ah"] is not None and gew_ah:
            f += gew_ah * float((ah_anteil(mk["ah"][0], mat) - mk["ah"][1]) ** 2)
        return f
    r = minimize(fehler, np.log([1.5, 1.2]), method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-11})
    return tuple(float(v) for v in np.exp(r.x))


# --------------------------------------------------------------------------- Ergebnis-Matrix und Bewertung

def matrix(lam, mu, rho, rho_w=b.RHO_GEWICHT, draw_f=b.DRAW_FAKTOR, sch=b.SCHAERFE, modus="dc", par=0.0):
    if modus == "bp":      # bivariate Poisson: gemeinsamer Anteil par
        l3 = min(par, 0.9 * min(lam, mu))
        a, c = poisson.pmf(G, lam - l3), poisson.pmf(G, mu - l3)
        mat = np.zeros((len(G), len(G)))
        for k in range(len(G)):
            pk = poisson.pmf(k, l3)
            if pk < 1e-12:
                break
            mat[k:, k:] += pk * np.outer(a[:len(G) - k], c[:len(G) - k])
    else:
        if modus == "nb":  # negative Binomialverteilung, Größe par (größer = näher an Poisson)
            ph, pa = nbinom.pmf(G, par, par / (par + lam)), nbinom.pmf(G, par, par / (par + mu))
        else:
            ph, pa = poisson.pmf(G, lam), poisson.pmf(G, mu)
        mat = np.outer(ph, pa)
        r = rho * rho_w
        mat[0, 0] *= 1 - lam * mu * r
        mat[0, 1] *= 1 + lam * r
        mat[1, 0] *= 1 + mu * r
        mat[1, 1] *= 1 - r
        mat = np.clip(mat, 0, None)
    if draw_f != 1.0:
        mat[np.diag_indices_from(mat)] *= draw_f
    mat = mat / mat.sum()
    if sch != 1.0:
        p = np.array([mat[k].sum() for k in MASKS])
        q = p ** sch
        q = q / q.sum()
        for k, pi, qi in zip(MASKS, p, q):
            if pi > 0:
                mat[k] *= qi / pi
    return mat


def punkte(th, ta, hg, ag):
    ex = th == hg and ta == ag
    tend = np.sign(th - ta) == np.sign(hg - ag)
    diff = (th - ta) == (hg - ag)
    return 4 if ex else 3 if diff and tend else 2 if tend else 0


# Punktetabelle: PKT[tipp_h, tipp_a, erg_h, erg_a] (für den Tipp nach erwarteten Punkten)
PKT = np.zeros((7, 7, len(G), len(G)))
for th in range(7):
    for ta in range(7):
        for hg in G:
            for ag in G:
                PKT[th, ta, hg, ag] = punkte(th, ta, hg, ag)


def tipp_heuristik(mat_tipp, lam, mu, naehe, spreizung):
    """wie DixonColes.predict: bestes Ergebnis der wahrscheinlichsten Tendenz nahe den erwarteten Toren"""
    tp = [mat_tipp[k].sum() for k in MASKS]
    mask = MASKS[int(np.argmax(tp))]
    best = np.where(mask, mat_tipp, -1).max()
    zd, zs = spreizung * (lam - mu), lam + mu
    cand = sorted(((a - c - zd) ** 2 + (a + c - zs) ** 2, -mat_tipp[a, c], a, c)
                  for a in range(len(G)) for c in range(len(G)) if mask[a, c] and mat_tipp[a, c] >= naehe * best)
    gewaehlt = {(x[2], x[3]) for x in cand}
    rest = sorted((-mat_tipp[a, c], a, c) for a in range(len(G)) for c in range(len(G))
                  if mask[a, c] and (a, c) not in gewaehlt)
    kand = [[int(a), int(c), float(mat_tipp[a, c])] for _, _, a, c in cand] + [[int(a), int(c), float(-q)] for q, a, c in rest]
    return {"tipp": kand[0][:2], "tipp_kandidaten": kand}


def tipp_erwartung(mat):
    """Tipp mit den meisten erwarteten Punkten (4/3/2)"""
    e = np.einsum("ijkl,kl->ij", PKT, mat)
    order = np.dstack(np.unravel_index(np.argsort(-e, axis=None), e.shape))[0]
    kand = [[int(a), int(c), float(e[a, c])] for a, c in order[:12]]
    return {"tipp": kand[0][:2], "tipp_kandidaten": kand}


class Daten:
    def __init__(self):
        ot.setup()
        self.ms = [m for day in ot.G["days"] for m in day]
        runs = pickle.loads((b.DATA_DIR / "opti_modelle.pkl").read_bytes())
        self.rows = runs["jetzt"]
        # seit dem Rechnen der Modelle neu beendete Spiele weglassen (sie stehen am Ende)
        self.ms = self.ms[:len(self.rows)]
        assert all((m.season, m.matchday, m.hg, m.ag) == (r[0], r[1], r[5], r[6]) for m, r in zip(self.ms, self.rows))
        self.fd = fd_laden(ot.G["ms"])
        self.saison = np.array([m.season for m in self.ms])
        self.aus = np.isin(self.saison, ot.AUSWAHL)
        self.pr = np.isin(self.saison, ot.PRUEFUNG)
        self.erg = [(m.hg, m.ag) for m in self.ms]
        self.o = np.array([0 if h > a else 1 if h == a else 2 for h, a in self.erg])
        self.tag = [(m.season, m.matchday) for m in self.ms]
        self._markt = {}

    def markt(self, quellen, zeit, ah=False, gew_ah=1.0):
        """erwartete Markt-Tore je Spiel; quellen = Liste (1X2-Anbieter, O/U-Anbieter), erster vorhandener zählt"""
        key = (tuple(quellen), zeit, ah, gew_ah)
        if key not in self._markt:
            out = []
            for m in self.ms:
                r, mt = self.fd.get(m.id), None
                if r:
                    for k1, kou in quellen:
                        mk = markt_lesen(r, k1, kou, k1 if ah else None, zeit)
                        if mk:
                            mt = markt_tore(mk, gew_ah)
                            break
                out.append(mt)
            self._markt[key] = out
        return self._markt[key]

    def mischen(self, markt, w):
        out = []
        for (s, md, lam, mu, rho, hg, ag), mk in zip(self.rows, markt):
            if mk is not None and w > 0:
                lam = math.exp((1 - w) * math.log(lam) + w * math.log(mk[0]))
                mu = math.exp((1 - w) * math.log(mu) + w * math.log(mk[1]))
            out.append((lam, mu, rho))
        return out

    def bewerte(self, lm, kal=None, tipps=None):
        """Je Spiel: Log-Loss 1X2, Log-Loss exaktes Ergebnis, (exakt, Tendenz, Punkte)."""
        kal = kal or {}
        mats = [matrix(lam, mu, rho, **kal) for lam, mu, rho in lm]
        ll = np.array([-math.log(max(mt[k].sum(), 1e-12)) for mt, k in zip(mats, (MASKS[i] for i in self.o))])
        lle = np.array([-math.log(max(mt[min(h, 10), min(a, 10)], 1e-12)) for mt, (h, a) in zip(mats, self.erg)])
        res = {"ll": ll, "lle": lle}
        if tipps is not None:
            res.update(self.tippen(lm, mats, kal, **tipps))
        return res

    def tippen(self, lm, mats, kal, naehe=b.TIPP_NAEHE, spreizung=b.TIPP_SPREIZUNG, remis=b.TIPP_REMIS,
               max_gleich=b.MAX_GLEICHE_TIPPS, art="heuristik", tmats=None):
        if art == "heuristik" and tmats is None:
            k2 = dict(kal)
            k2["draw_f"] = remis
            tmats = [matrix(lam, mu, rho, **k2) for lam, mu, rho in lm]
        preds = []
        for i, (lam, mu, _) in enumerate(lm):
            preds.append(tipp_heuristik(tmats[i], lam, mu, naehe, spreizung) if art == "heuristik"
                         else tipp_erwartung(mats[i] if tmats is None else tmats[i]))
        by_day = {}
        for i, t in enumerate(self.tag):
            by_day.setdefault(t, []).append(preds[i])
        for day in by_day.values():
            b.begrenze_tipps(day, max_gleich)
        pk = np.array([punkte(p["tipp"][0], p["tipp"][1], h, a) for p, (h, a) in zip(preds, self.erg)])
        return {"exakt": pk == 4, "tend": pk >= 2, "pkt": pk}

    def zeile(self, name, r, ref=None):
        s = f"  {name:<52}"
        for key, lab in (("ll", "1X2"), ("lle", "Ergebnis")):
            a, p = r[key][self.aus].mean(), r[key][self.pr].mean()
            if ref is not None:
                d = r[key] - ref[key]
                se_p = d[self.pr].std(ddof=1) / math.sqrt(self.pr.sum())
                s += f" | {lab} {a:.4f}/{p:.4f} ({d[self.aus].mean():+.4f}/{d[self.pr].mean():+.4f}±{se_p:.4f})"
            else:
                s += f" | {lab} {a:.4f}/{p:.4f}"
        if "pkt" in r and ref is not None and "pkt" in ref:
            dp = r["pkt"] - ref["pkt"]
            s += f" | Pkt-Diff {dp[self.aus].mean():+.3f}±{dp[self.aus].std(ddof=1) / math.sqrt(self.aus.sum()):.3f}" \
                 f"/{dp[self.pr].mean():+.3f}±{dp[self.pr].std(ddof=1) / math.sqrt(self.pr.sum()):.3f}"
        if "pkt" in r:
            s += f" | exakt {r['exakt'][self.aus].mean():.1%}/{r['exakt'][self.pr].mean():.1%}" \
                 f" Tend {r['tend'][self.aus].mean():.1%}/{r['tend'][self.pr].mean():.1%}" \
                 f" Pkt {r['pkt'][self.aus].mean():.3f}/{r['pkt'][self.pr].mean():.3f}"
        return s


AKTUELL = ([("Avg", "Avg")], "")


def teil_a(d):
    print("\nA) Quellen der Quoten (Mischung 50 %, Kalibrierung wie im Programm) – Werte Auswahl/Prüfung")
    ref = d.bewerte(d.mischen(d.markt(*AKTUELL), 0.5), tipps={})
    print(d.zeile("jetzt: Marktdurchschnitt Freitag + Ü/U", ref))
    print(d.zeile("nur Modell", d.bewerte(d.mischen(d.markt(*AKTUELL), 0.0), tipps={}), ref))
    varianten = {
        "Pinnacle Freitag + Pinnacle-Ü/U (sonst Durchschnitt)": ([("PS", "PS"), ("Avg", "Avg")], "", False),
        "Pinnacle Freitag + Durchschnitts-Ü/U": ([("PS", "Avg"), ("Avg", "Avg")], "", False),
        "Bet365 Freitag + Bet365-Ü/U": ([("B365", "B365"), ("Avg", "Avg")], "", False),
        "Durchschnitt Freitag + Ü/U + Handicap": ([("Avg", "Avg")], "", True),
        "Pinnacle Freitag + Ü/U + Handicap": ([("PS", "PS"), ("Avg", "Avg")], "", True),
        "Durchschnitt Schluss + Ü/U": ([("Avg", "Avg")], "C", False),
        "Pinnacle Schluss + Ü/U": ([("PS", "PS"), ("Avg", "Avg")], "C", False),
        "Bet365 Schluss + Ü/U": ([("B365", "B365"), ("Avg", "Avg")], "C", False),
        "Pinnacle Schluss + Ü/U + Handicap": ([("PS", "PS"), ("Avg", "Avg")], "C", True),
    }
    best = {}
    for name, (q, z, ah) in varianten.items():
        mk = d.markt(q, z, ah)
        r = d.bewerte(d.mischen(mk, 0.5), tipps={})
        print(d.zeile(name, r, ref))
        # bester Marktanteil nach Auswahl
        ws = (0.4, 0.5, 0.6, 0.7, 0.8)
        lls = {w: d.bewerte(d.mischen(mk, w))["ll"] for w in ws}
        wb = min(ws, key=lambda w: lls[w][d.aus].mean())
        best[name] = (wb, lls[wb][d.aus].mean(), lls[wb][d.pr].mean())
    print("\n  bester Marktanteil je Quelle (nach Auswahl):")
    for name, (wb, a, p) in best.items():
        print(f"    {name:<52} {wb:.0%}  1X2 {a:.4f}/{p:.4f}")


def teil_b(d, quelle, w):
    print(f"\nB) Kalibrierung und Marktanteil neu (Quelle {quelle[0][0][0]} {quelle[1] or 'Freitag'})")
    ref = d.bewerte(d.mischen(d.markt(*quelle), w))
    print(d.zeile(f"jetzt: Anteil {w:.0%} rho {b.RHO_GEWICHT} Remis {b.DRAW_FAKTOR} Schärfe {b.SCHAERFE}", ref))
    res = []
    for wm in (0.5, 0.6, 0.7, 0.8):
        lm = d.mischen(d.markt(*quelle), wm)
        beste = []
        for rw, df, sc in itertools.product((0.5, 1.0, 1.5), (1.0, 1.05, 1.1, 1.15, 1.2), (0.9, 1.0, 1.1, 1.2, 1.3)):
            r = d.bewerte(lm, dict(rho_w=rw, draw_f=df, sch=sc))
            beste.append((r["ll"][d.aus].mean() + r["lle"][d.aus].mean(), (wm, rw, df, sc), r))
        beste.sort(key=lambda t: t[0])
        res += beste[:3]
        for _, g, r in beste[:2]:
            print(d.zeile(f"Anteil {g[0]:.0%} rho {g[1]} Remis {g[2]} Schärfe {g[3]}", r, ref))
    res.sort(key=lambda t: t[0])
    g = res[0][1]
    print(f"  beste nach Auswahl: Anteil {g[0]:.0%} rho {g[1]} Remis {g[2]} Schärfe {g[3]}")
    return g


def teil_c(d, quelle, w, kal):
    print("\nC) Ergebnisverteilung (Kalibrierung aus B, Remis/Schärfe je Variante neu)")
    lm = d.mischen(d.markt(*quelle), w)
    k0 = dict(rho_w=kal[0], draw_f=kal[1], sch=kal[2])
    ref = d.bewerte(lm, k0)
    print(d.zeile("Dixon-Coles (wie B)", ref))
    for modus, pars in (("bp", (0.05, 0.1, 0.15, 0.2)), ("nb", (5.0, 10.0, 20.0, 50.0))):
        for par in pars:
            best = None
            for df, sc in itertools.product((1.0, 1.05, 1.1, 1.15), (1.0, 1.1, 1.2, 1.3)):
                r = d.bewerte(lm, dict(rho_w=kal[0], draw_f=df, sch=sc, modus=modus, par=par))
                v = r["ll"][d.aus].mean() + r["lle"][d.aus].mean()
                if best is None or v < best[0]:
                    best = (v, (df, sc), r)
            name = {"bp": "bivariate Poisson, gemeinsam", "nb": "neg. Binomial, Größe"}[modus]
            print(d.zeile(f"{name} {par} (Remis {best[1][0]}, Schärfe {best[1][1]})", best[2], ref))


def teil_d(d, quelle, w, kal):
    print("\nD) Tipp-Regel (Werte: Punkte je Spiel Auswahl/Prüfung)")
    lm = d.mischen(d.markt(*quelle), w)
    k0 = dict(rho_w=kal[0], draw_f=kal[1], sch=kal[2])
    mats = [matrix(lam, mu, rho, **k0) for lam, mu, rho in lm]
    ref = d.bewerte(lm, k0, tipps={})
    print(d.zeile(f"jetzt: Nähe {b.TIPP_NAEHE} Spreizung {b.TIPP_SPREIZUNG} Remis {b.TIPP_REMIS} max {b.MAX_GLEICHE_TIPPS}", ref))
    for mg in (4, 6, 9, 99):
        r = dict(ref, **d.tippen(lm, mats, k0, art="erwartung", max_gleich=mg))
        print(d.zeile(f"erwartete Punkte, max. {mg} gleiche Tipps", r, ref))
    tm_cache = {}
    res = []
    for remis in (1.0, 1.1, 1.2, 1.3, 1.4):
        k2 = dict(k0)
        k2["draw_f"] = remis
        tm_cache[remis] = [matrix(lam, mu, rho, **k2) for lam, mu, rho in lm]
        for naehe, spr, mg in itertools.product((0.5, 0.6, 0.7, 0.8, 0.9, 1.0), (1.0, 1.25, 1.5, 1.75), (4, 6, 9)):
            r = d.tippen(lm, mats, k0, naehe=naehe, spreizung=spr, remis=remis, max_gleich=mg, tmats=tm_cache[remis])
            res.append((r["pkt"][d.aus].mean(), (naehe, spr, remis, mg), r))
    res.sort(key=lambda t: -t[0])
    print("  beste 8 nach Auswahl:")
    for _, g, r in res[:8]:
        print(d.zeile(f"Nähe {g[0]} Spreizung {g[1]} Remis {g[2]} max {g[3]}", dict(ref, **r), ref))
    for remis in (1.0, 1.2, 1.4):
        r = dict(ref, **d.tippen(lm, tm_cache[remis], k0, art="erwartung", max_gleich=99, tmats=tm_cache[remis]))
        print(d.zeile(f"erwartete Punkte mit Remis-Faktor {remis}", r, ref))


def teil_e(d, quelle, w, kal):
    print("\nE) Ruhetage und Europapokal")
    f = b.DATA_DIR / "wochenspiele.json"
    if not f.exists():
        print("  daten/wochenspiele.json fehlt – erst europa_daten.py laufen lassen")
        return
    woche = json.loads(f.read_text("utf-8"))["spiele"]
    teams = {}
    for m in ot.G["ms"]:
        if m.league == "bl1":
            teams[m.home_id] = (m.home, m.home_full)
    bl_namen = set((b.DATA_DIR / "espn_bl_namen.txt").read_text("utf-8").split("\n")) - {""}
    namen = {}
    for s in woche:
        for nm in (s["heim"], s["gast"]):
            if nm in namen:
                continue
            if nm not in bl_namen:
                namen[nm] = None
                continue
            best = max(((b._sim(v, nm), tid) for tid, v in teams.items()), default=(0, None))
            namen[nm] = best[1] if best[0] >= 0.6 else None
    zugeordnet = sorted({(nm, teams[t][0]) for nm, t in namen.items() if t})
    print(f"  {len(woche)} Wochenspiele; zugeordnete Vereinsnamen: " + "; ".join(f"{a}→{c}" for a, c in zugeordnet))
    termine = {}
    for s in woche:
        dt = datetime.fromisoformat(s["datum"].replace("Z", "+00:00"))
        for nm in (s["heim"], s["gast"]):
            if namen.get(nm):
                termine.setdefault(namen[nm], []).append((dt, "europa" if s["wettbewerb"].startswith("uefa") else "pokal"))
    for m in ot.G["ms"]:
        if m.finished:
            for t in (m.home_id, m.away_id):
                termine.setdefault(t, []).append((m.kickoff, "liga"))
    for v in termine.values():
        v.sort()

    def merkmale(t, ko):
        vor = [x for x in termine.get(t, []) if x[0] < ko - b.timedelta(hours=12)]
        if not vor:
            return 7.0, 0.0
        tage = (ko - vor[-1][0]).total_seconds() / 86400
        euro = 1.0 if vor[-1][1] == "europa" and tage < 5 else 0.0
        return min(max(tage, 2.0), 7.0), euro

    X = np.array([merkmale(m.home_id, m.kickoff) + merkmale(m.away_id, m.kickoff) for m in d.ms])
    print(f"  Spiele mit Europapokal davor (≤4 Tage): Heim {int(X[:, 1].sum())}, Gast {int(X[:, 3].sum())}; "
          f"Ruhetage Ø {X[:, 0].mean():.1f}")
    for wm, name in ((0.0, "nur Modell"), (w, "Mischung")):
        lm = d.mischen(d.markt(*quelle), wm)
        lam0 = np.array([x[0] for x in lm])
        mu0 = np.array([x[1] for x in lm])
        hg = np.array([e[0] for e in d.erg])
        ag = np.array([e[1] for e in d.erg])
        dr = (X[:, 0] - X[:, 2]) / 5.0     # Ruhetage-Vorsprung Heim
        de = X[:, 1] - X[:, 3]             # Europapokal-Belastung Heim minus Gast

        def nll(beta, idx):
            l = lam0 * np.exp(beta[0] * dr - beta[1] * de)
            u = mu0 * np.exp(-beta[0] * dr + beta[1] * de)
            return -(poisson.logpmf(hg[idx], l[idx]) + poisson.logpmf(ag[idx], u[idx])).sum()
        r = minimize(nll, [0.0, 0.0], args=(d.aus,), method="Nelder-Mead")
        beta = r.x
        lm2 = [(la * math.exp(beta[0] * a - beta[1] * c), mu * math.exp(-beta[0] * a + beta[1] * c), rho)
               for (la, mu, rho), a, c in zip(lm, dr, de)]
        k0 = dict(rho_w=kal[0], draw_f=kal[1], sch=kal[2])
        ref = d.bewerte(lm, k0, tipps={})
        neu = d.bewerte(lm2, k0, tipps={})
        print(f"  {name}: Effekt Ruhetage {beta[0]:+.3f} je 5 Tage, Europapokal {beta[1]:+.3f}")
        print(d.zeile(f"{name} ohne", ref))
        print(d.zeile(f"{name} mit Ruhetagen/Europapokal", neu, ref))


def main():
    teile = sys.argv[1:] or list("ABCDE")
    d = Daten()
    print(f"{len(d.ms)} Spiele (Auswahl {d.aus.sum()}, Prüfung {d.pr.sum()}), mit football-data-Quoten {sum(m.id in d.fd for m in d.ms)}")
    cfg = json.loads((b.DATA_DIR / "verbesserung_wahl.json").read_text()) if (b.DATA_DIR / "verbesserung_wahl.json").exists() else {}
    quelle = (cfg.get("quellen") and [tuple(x) for x in cfg["quellen"]] or AKTUELL[0], cfg.get("zeit", ""))
    w = cfg.get("w", 0.5)
    kal = tuple(cfg.get("kal", (b.RHO_GEWICHT, b.DRAW_FAKTOR, b.SCHAERFE)))
    if "A" in teile:
        teil_a(d)
    if "B" in teile:
        w, *kal = teil_b(d, quelle, w)
        kal = tuple(kal)
    if "C" in teile:
        teil_c(d, quelle, w, kal)
    if "D" in teile:
        teil_d(d, quelle, w, kal)
    if "E" in teile:
        teil_e(d, quelle, w, kal)


if __name__ == "__main__":
    main()
