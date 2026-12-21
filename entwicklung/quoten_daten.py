#!/usr/bin/env python3
"""Lädt die Wettquoten aller Anbieter aus den ESPN-Spielberichten (1. Bundesliga) für den Test
in quoten_test.py. Ergebnis: daten/quoten_roh.json (Rohdaten je Spiel, ohne Links und Logos).

    python quoten_daten.py [--ab 2022]
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bundesliga_tipp as b  # noqa: E402

ZIEL = b.DATA_DIR / "quoten_roh.json"


def schlank(o):
    if isinstance(o, dict):
        return {k: schlank(v) for k, v in o.items() if k not in ("team", "link", "links", "logos")}
    if isinstance(o, list):
        return [schlank(v) for v in o]
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ab", type=int, default=2022)
    a = ap.parse_args()
    now = datetime.now(timezone.utc)
    b.SEASONS_BACK = 5
    ms = [m for m in b.load_matches(now, True) if m.league == "bl1" and m.season >= a.ab and m.finished]
    have = json.loads(ZIEL.read_text("utf-8")) if ZIEL.exists() else {}
    need = [m for m in ms if str(m.id) not in have]
    by_date = {}
    for m in need:
        by_date.setdefault(m.kickoff.strftime("%Y%m%d"), []).append(m)

    def day(date):
        try:
            return date, b._get_json(f"{b.ESPN}/scoreboard?dates={date}").get("events", [])
        except RuntimeError:
            return date, []

    with ThreadPoolExecutor(6) as ex:
        days = dict(ex.map(day, by_date))
    pairs = []
    for date, mm in by_date.items():
        cand = []
        for e in days.get(date, []):
            cs = {c["homeAway"]: c for c in e["competitions"][0]["competitors"]}
            if "home" in cs and "away" in cs:
                cand.append((e["id"], cs["home"]["team"]["displayName"], cs["away"]["team"]["displayName"],
                             str(cs["home"].get("score")), str(cs["away"].get("score"))))
        for m in mm:
            sc = [(b._sim((m.home, m.home_full), c[1]) + b._sim((m.away, m.away_full), c[2]), c)
                  for c in cand if c[3] == str(m.hg) and c[4] == str(m.ag)]
            if sc:
                s, c = max(sc, key=lambda t: t[0])
                if s >= 0.9:
                    pairs.append((m, c[0]))

    def summ(pair):
        m, eid = pair
        try:
            s = b._get_json(f"{b.ESPN}/summary?event={eid}")
        except RuntimeError:
            return m, None
        return m, schlank((s.get("odds") or []) + (s.get("pickcenter") or []))

    with ThreadPoolExecutor(6) as ex:
        for m, od in ex.map(summ, pairs):
            if od is not None:
                have[str(m.id)] = {"saison": m.season, "quoten": od}
    ZIEL.write_text(json.dumps(have), "utf-8")
    print(f"{len(have)} Spiele mit Quoten-Rohdaten gespeichert")


if __name__ == "__main__":
    main()
