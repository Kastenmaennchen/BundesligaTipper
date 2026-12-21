#!/usr/bin/env python3
"""Lädt die Spiele unter der Woche (Champions League, Europa League, Conference League, DFB-Pokal)
seit Sommer 2022 von ESPN – für den Test, ob Ruhetage und Europapokal-Belastung die Prognose verbessern.
Ergebnis: daten/wochenspiele.json  [{"datum": ISO, "wettbewerb": slug, "heim": Name, "gast": Name}]

    python europa_daten.py
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bundesliga_tipp as b  # noqa: E402

ZIEL = b.DATA_DIR / "wochenspiele.json"
WETTBEWERBE = ["uefa.champions", "uefa.europa", "uefa.europa.conf", "ger.dfb_pokal"]
BASIS = "https://site.api.espn.com/apis/site/v2/sports/soccer"


def tage():
    d, ende = date(2022, 7, 15), datetime.now(timezone.utc).date()
    while d <= ende:
        if d.weekday() in (1, 2, 3) and not (6 <= d.month <= 6 or (d.month == 7 and d.day < 15)):
            yield d
        d += timedelta(days=1)


def holen(arg):
    slug, d = arg
    try:
        j = b._get_json(f"{BASIS}/{slug}/scoreboard?dates={d:%Y%m%d}")
    except Exception:  # noqa: BLE001
        return arg, None
    out = []
    for e in j.get("events", []):
        cs = {c["homeAway"]: c for c in e["competitions"][0]["competitors"]}
        if "home" in cs and "away" in cs:
            out.append({"datum": e["date"], "wettbewerb": slug,
                        "heim": cs["home"]["team"]["displayName"], "gast": cs["away"]["team"]["displayName"]})
    return arg, out


def main():
    alt = json.loads(ZIEL.read_text("utf-8")) if ZIEL.exists() else {"spiele": [], "geladen": []}
    fertig = set(alt["geladen"])
    jobs = [(s, d) for d in tage() for s in WETTBEWERBE if f"{s}|{d}" not in fertig]
    print(f"{len(jobs)} Abrufe")
    spiele, fehler = alt["spiele"], 0
    with ThreadPoolExecutor(6) as ex:
        for (s, d), res in ex.map(holen, jobs):
            if res is None:
                fehler += 1
                continue
            spiele += res
            fertig.add(f"{s}|{d}")
    ZIEL.write_text(json.dumps({"spiele": spiele, "geladen": sorted(fertig)}), "utf-8")
    print(f"{len(spiele)} Spiele gespeichert, {fehler} Abrufe fehlgeschlagen")


if __name__ == "__main__":
    main()
