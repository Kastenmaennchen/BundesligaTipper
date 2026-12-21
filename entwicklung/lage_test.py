#!/usr/bin/env python3
"""Zwei Vorschläge aus Frage 9 des Artikels, Walk-Forward wie quoten_nachpruefung.py (dieselben Prognosen):

  F  Sehr sichere Prognosen abschwächen: Schärfe nur bis zu einer Schwelle, bzw. Mischung mit den
     Grundhäufigkeiten, wenn der Favorit über einer Schwelle liegt
  L  Marktanteil je nach Lage: eigener Anteil zu Saisonbeginn (bis Spieltag S) oder bei Spielen mit Aufsteigern

Einstellung auf 2022/23–2024/25 (Log-Loss), Prüfung auf 2025/26 + 2026/27. Übernommen wird nur, was in
beiden Teilen besser ist. Vorher quoten_nachpruefung.py laufen lassen (daten/nachpruefung_zeilen.pkl).

    python lage_test.py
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

BASIS = np.array([0.43, 0.25, 0.32])   # langjährige Häufigkeiten Heimsieg / Remis / Auswärtssieg


def main():
    ot.setup()
    ms = [m for day in ot.G["days"] for m in day]
    z = pickle.loads((b.DATA_DIR / "nachpruefung_zeilen.pkl").read_bytes())
    assert z["ids"] == [m.id for m in ms], "erst quoten_nachpruefung.py laufen lassen"
    rows, fd = z["rows"], v.fd_laden(ot.G["ms"])
    markt = []
    for m in ms:
        mk = v.markt_lesen(fd[m.id], "Avg", "Avg", None, "") if m.id in fd else None
        markt.append(v.markt_tore(mk) if mk else None)
    saison = np.array([m.season for m in ms])
    spieltag = np.array([m.matchday for m in ms])
    hat = np.array([x is not None for x in markt])
    aus, pr = np.isin(saison, (2022, 2023, 2024)) & hat, np.isin(saison, (2025, 2026)) & hat
    o = np.array([0 if m.hg > m.ag else 1 if m.hg == m.ag else 2 for m in ms])
    # Aufsteiger: Team war in der Vorsaison nicht in der 1. Liga
    erste = {}
    for m in ot.G["ms"]:
        if m.league == "bl1":
            erste.setdefault(m.season, set()).update((m.home_id, m.away_id))
    neu = np.array([m.home_id not in erste.get(m.season - 1, ()) or m.away_id not in erste.get(m.season - 1, ()) for m in ms])

    def probs(w, sch=b.SCHAERFE):
        """1-X-2 je Spiel bei Marktanteil w (Zahl oder Feld je Spiel)"""
        w = np.broadcast_to(w, len(ms))
        out = np.empty((len(ms), 3))
        for i, ((_, _, lam, mu, rho, _, _), mk) in enumerate(zip(rows, markt)):
            if mk is not None:
                lam = math.exp((1 - w[i]) * math.log(lam) + w[i] * math.log(mk[0]))
                mu = math.exp((1 - w[i]) * math.log(mu) + w[i] * math.log(mk[1]))
            mat = v.matrix(lam, mu, rho, sch=sch)
            out[i] = [mat[k].sum() for k in v.MASKS]
        return out

    def ll(p):
        return -np.log(np.maximum(p[np.arange(len(ms)), o], 1e-12))

    p0 = probs(b.QUOTEN_ANTEIL)
    ref = ll(p0)
    print(f"{int(aus.sum())} Spiele Auswahl, {int(pr.sum())} Prüfung; jetzt: {ref[aus].mean():.4f} / {ref[pr].mean():.4f}")

    def zeile(name, p, extra=""):
        d = ll(p) - ref
        f = lambda k: f"{d[k].mean():+.4f} ± {d[k].std(ddof=1) / math.sqrt(k.sum()):.4f}"
        print(f"  {name:<46} Auswahl {f(aus)} | Prüfung {f(pr)}{extra}")
        return d[aus].mean()

    fav = p0.max(axis=1)
    treffer = (p0.argmax(axis=1) == o)
    print("\nKalibrierung der Favoriten (jetzt): vorhergesagt → eingetreten")
    for lo, hi in ((.5, .6), (.6, .7), (.7, .8), (.8, 1.01)):
        for name, k in (("Auswahl", aus), ("Prüfung", pr)):
            q = k & (fav >= lo) & (fav < hi)
            print(f"  {lo:.0%}–{min(hi, 1):.0%} {name}: {fav[q].mean():.1%} → {treffer[q].mean():.1%} (n={int(q.sum())})", end="   ")
        print()

    print("\nF) sehr sichere Prognosen abschwächen")
    ohne = probs(b.QUOTEN_ANTEIL, sch=1.0)
    res = []
    for s in (0.6, 0.7, 0.75, 0.8):
        p = np.where((fav >= s)[:, None], ohne, p0)
        res.append((zeile(f"keine Schärfe, wenn Favorit ≥ {s:.0%}", p), p))
        for a in (0.05, 0.1, 0.15):
            p = np.where((fav >= s)[:, None], (1 - a) * p0 + a * BASIS, p0)
            res.append((zeile(f"Favorit ≥ {s:.0%}: {a:.0%} Grundhäufigkeit", p), p))
    zeile("→ beste nach Auswahl", min(res, key=lambda t: t[0])[1])

    print("\nL) Marktanteil je nach Lage")
    ps = {w: probs(w) for w in (0.25, 0.5, 0.75, 1.0)}
    res = []
    for name, lage in [(f"bis Spieltag {s}", spieltag <= s) for s in (5, 8, 11)] + [("mit Aufsteiger", neu)]:
        for w in (0.25, 0.75, 1.0):
            p = np.where(lage[:, None], ps[w], ps[0.5])
            res.append((zeile(f"{name}: Markt {w:.0%}, sonst 50 %", p, f"  (n={int((lage & aus).sum())}/{int((lage & pr).sum())})"), p))
    zeile("→ beste nach Auswahl", min(res, key=lambda t: t[0])[1])


if __name__ == "__main__":
    main()
