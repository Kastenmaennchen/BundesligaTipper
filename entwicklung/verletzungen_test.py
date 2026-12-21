#!/usr/bin/env python3
"""Verbessern Verletzungsmeldungen (API-Football) die Prognosen? Walk-Forward-Test an den Saisons
2022/23 bis 2024/25 (mehr gibt der kostenlose API-Tarif nicht her). Verglichen werden Varianten der
Ausfall-Erkennung im Modell; alles andere bleibt wie im Programm.

Voraussetzung: daten/verletzungen_<saison>.json (Antworten von /injuries?league=78&season=<saison>).

    python verletzungen_test.py
"""
import bisect
import json
import math
import multiprocessing as mp
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bundesliga_tipp as b  # noqa: E402

SAISONS = (2022, 2023, 2024)
G = {}


def name_passt(api_name: str, espn_name: str) -> bool:
    """„Y. Borges Sanches“ ↔ „Yvandro Borges Sanches“; „Buta“ ↔ „Buta“."""
    a, e = b._norm(api_name), b._norm(espn_name)
    if not a or not e:
        return False
    if a == e:
        return True
    teile = api_name.replace(".", ". ").split()
    if len(teile) >= 2 and teile[0].endswith("."):
        nach = b._norm(" ".join(teile[1:]))
        return e.endswith(nach) and e[:1] == b._norm(teile[0])[:1]
    return e.endswith(a) or a.endswith(e.split()[-1]) and len(e.split()[-1]) > 3


def verletzungen_zuordnen(ms):
    """{(team_id, match_id): [Namen]} – nur „Missing Fixture“ (sicher fehlend)."""
    by_day = {}
    for m in ms:
        if m.league == "bl1":
            by_day.setdefault(m.kickoff.strftime("%Y-%m-%d"), []).append(m)
    out, treffer, gesamt = {}, 0, 0
    for s in SAISONS:
        d = json.loads((b.DATA_DIR / f"verletzungen_{s}.json").read_text("utf-8"))
        for r in d["response"]:
            if r["player"]["type"] != "Missing Fixture":
                continue
            gesamt += 1
            day = r["fixture"]["date"][:10]
            team = r["team"]["name"]
            best = None
            for m in by_day.get(day, []):
                for tid, nm, full in ((m.home_id, m.home, m.home_full), (m.away_id, m.away, m.away_full)):
                    sc = b._sim((nm, full), team)
                    if best is None or sc > best[0]:
                        best = (sc, tid, m.id)
            if best and best[0] >= 0.5:
                out.setdefault((best[1], best[2]), []).append(r["player"]["name"])
                treffer += 1
    return out, treffer, gesamt


class Feats(b.Features):
    def absence(self, team, m):
        mode = self.absence_mode
        key = (team, m.id, mode)
        if key in self._abs_cache:
            return self._abs_cache[key]
        res = {"wert": 0.0, "fehlen": []}
        hist = self.lineups.get(team, [])
        i = bisect.bisect_left(self.lu_times.get(team, []), m.kickoff)
        prev = hist[max(0, i - b.AUSFALL_SPIELE):i]
        if len(prev) >= 4:
            n = len(prev)
            starts, ga, names = {}, {}, {}
            for _, _, _, rows in prev:
                for pid, name, st, _sub, g, a, _y, _r in rows:
                    names[pid] = name
                    if st:
                        starts[pid] = starts.get(pid, 0) + 1
                    ga[pid] = ga.get(pid, 0) + g + a
            imp = {pid: (c / n) * (1 + min(ga.get(pid, 0) / c, 1.0)) for pid, c in starts.items() if c / n >= 0.5}
            keys = dict(sorted(imp.items(), key=lambda kv: -kv[1])[:11])
            total = sum(keys.values()) or 1.0
            _, last_season, _, last_rows = prev[-1]
            in_squad = {r[0] for r in last_rows}
            season_y = {}
            for _, ssn, _, rows in hist[:i]:
                if ssn == last_season:
                    for r in rows:
                        season_y[r[0]] = season_y.get(r[0], 0) + r[6]
            sperre = {r[0] for r in last_rows if r[0] in keys and (r[7] > 0 or (r[6] > 0 and season_y.get(r[0], 0) in (5, 10, 15)))}
            kader = {pid for pid in keys if pid not in in_squad}
            inj_names = self.verletzt.get((team, m.id))
            inj = {pid for pid in keys if inj_names and any(name_passt(x, names.get(pid, "")) for x in inj_names)}
            hat_daten = m.season in SAISONS
            if mode == "vorher":
                out = sperre | kader
            elif mode == "verletzung":
                out = sperre | (inj if hat_daten else kader)
            elif mode == "kombi":
                out = sperre | kader | inj
            else:   # "aufstellung": echte Startelf (nur als Obergrenze)
                cur = next((x for x in hist[i:i + 1] if x[2] == m.id), None)
                xi = {r[0] for r in cur[3] if r[2]} if cur else set()
                out = {pid for pid in keys if pid not in xi} if cur else sperre | kader
            res = {"wert": sum(keys[p] for p in out) / total, "fehlen": sorted(names.get(p, p) for p in out)}
        self._abs_cache[key] = res
        return res


def setup():
    now = datetime.now(timezone.utc)
    b.SEASONS_BACK = 5
    ms = b.load_matches(now, True)
    st = b.load_stats(ms, now, True)
    feats = Feats(ms, st)
    feats.verletzt, treffer, gesamt = verletzungen_zuordnen(ms)
    G.update(ms=ms, feats=feats)
    return treffer, gesamt


def lauf(mode):
    ms, feats = G["ms"], G["feats"]
    feats.absence_mode = mode
    days = {}
    for m in ms:
        if m.league == "bl1" and m.finished and m.season in SAISONS:
            days.setdefault((m.season, m.matchday), []).append(m)
    out, gam = [], []
    for k in sorted(days):
        day = sorted(days[k], key=lambda m: m.kickoff)
        model = b.DixonColes(0.0007, 3.0, 0.5).fit(ms, day[0].kickoff, feats)
        gam.append(model.gamma_aus)
        preds = [model.predict(m) for m in day]
        b.begrenze_tipps(preds)
        for m, p in zip(day, preds):
            out.append((m.season, p["home"], p["draw"], p["away"], p["tipp"][0], p["tipp"][1], m.hg, m.ag))
    return mode, np.array(out, float), float(np.mean(gam))


def kennzahlen(a):
    o = np.where(a[:, 6] > a[:, 7], 0, np.where(a[:, 6] == a[:, 7], 1, 2))
    ll = -np.log(np.maximum(a[np.arange(len(a)), 1 + o], 1e-12))
    ex = (a[:, 4] == a[:, 6]) & (a[:, 5] == a[:, 7])
    tend = np.sign(a[:, 4] - a[:, 5]) == np.sign(a[:, 6] - a[:, 7])
    diff = (a[:, 4] - a[:, 5]) == (a[:, 6] - a[:, 7])
    pkt = np.where(ex, 4, np.where(diff & tend, 3, np.where(tend, 2, 0)))
    return ll, ex, tend, pkt


def main():
    treffer, gesamt = setup()
    print(f"Verletzungsmeldungen „fehlt sicher“: {gesamt}, davon {treffer} einem Spiel zugeordnet")
    f = G["feats"]
    # Wie viele Schlüsselspieler-Ausfälle erkennt welche Variante?
    with mp.get_context("fork").Pool(4) as pool:
        res = pool.map(lauf, ["vorher", "verletzung", "kombi", "aufstellung"])
    namen = {"vorher": "bisher (Sperren + nicht im letzten Kader)", "verletzung": "Sperren + Verletzungsliste",
             "kombi": "beides kombiniert", "aufstellung": "echte Startelf (Obergrenze, vorher unbekannt)"}
    ref = kennzahlen(res[0][1])[0]
    print("\nVariante                                        | Log-Loss (22/23 23/24 24/25) | Tendenz | exakt | Punkte | Effekt | Diff. zu bisher")
    for mode, a, g in res:
        ll, ex, tend, pkt = kennzahlen(a)
        per = " ".join(f"{ll[a[:, 0] == s].mean():.4f}" for s in SAISONS)
        d = ll - ref
        print(f"  {namen[mode]:<46}| {ll.mean():.4f} ({per}) | {tend.mean():.1%} | {ex.mean():.1%} | {pkt.mean():.3f} | "
              f"{g:+.2f} | {d.mean():+.4f} ± {d.std(ddof=1) / math.sqrt(len(d)):.4f}")
    # Wie oft fehlten Schlüsselspieler laut Variante (Saisons 2022–2024)?
    ms = [m for m in G["ms"] if m.league == "bl1" and m.finished and m.season in SAISONS]
    for mode in ("vorher", "verletzung", "kombi", "aufstellung"):
        f.absence_mode = mode
        w = [f.absence(t, m)["wert"] for m in ms for t in (m.home_id, m.away_id)]
        print(f"  {namen[mode]:<46} Ø fehlende Stammkraft {np.mean(w):.1%}, Spiele mit Ausfall {np.mean(np.array(w) > 0):.0%}")


if __name__ == "__main__":
    main()
