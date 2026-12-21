#!/usr/bin/env python3
"""Baut die öffentliche Website (z. B. für GitHub Pages) aus dem Dashboard und den exportierten Daten.

    python site_build.py ZIELORDNER [--export export]

Seite und Schriften werden nur geschrieben, wenn sie sich geändert haben; die Daten (data/*.json)
werden immer aus dem Export-Ordner kopiert. Der nächtliche Lauf braucht nur den Daten-Teil:

    python site_build.py ZIELORDNER --nur-daten

Im Repository (aus entwicklung/):  python site_build.py .. --nur-seite
"""
import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_FILES = ["prognosen", "protokoll", "staerken", "modell", "statistik", "ereignisse"]

HEAD = """<!doctype html>
<html lang="de">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>Bundesliga-Tipp</title>
<meta name="description" content="Prognosen, Tabelle und Analysen zur Bundesliga – berechnet mit einem eigenen statistischen Modell.">
<meta name="theme-color" content="#c4122f">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="default">
<meta name="apple-mobile-web-app-title" content="Bundesliga-Tipp">
<link rel="manifest" href="manifest.webmanifest">
<link rel="icon" href="icon.svg" type="image/svg+xml">
<link rel="apple-touch-icon" href="apple-touch-icon.png">
<link rel="icon" href="icon-192.png" type="image/png" sizes="192x192">
<link rel="stylesheet" href="fonts.css">
<style>
  :root { --font-anthropic-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, "Helvetica Neue", Arial, sans-serif; color-scheme: light dark; }
  html, body { margin: 0; background: #edeff1; min-height: 100%; }
  @media (prefers-color-scheme: dark) { html, body { background: #0f1218; } }
  body { padding-bottom: env(safe-area-inset-bottom, 0px); }
  .dash-skeleton { position: relative; color: transparent !important; }
  .dash-skeleton::after { content: ""; position: absolute; inset: 6px 0; border-radius: 2px; background: linear-gradient(90deg, rgba(128,128,128,.08), rgba(128,128,128,.16), rgba(128,128,128,.08)); }
</style>
<script src="d3.min.js"></script>
<script src="site.js"></script>
</head>
<body>
<div id="dash-root" class="bt-site">
"""

FOOT = """
</div>
</body>
</html>
"""

ARTIKEL_KARTE = """<div class="bt-card" id="artikel-box">
        <div class="bt-card-h"><h2>Das Modell ausführlich</h2></div>
        <p class="bt-note">Wie das Modell rechnet, warum jede Einstellung so gewählt ist und was getestet und wieder verworfen wurde, erklärt ein Fachartikel mit Formeln, Abbildungen und einer Ergebnis-Tafel zum Ausprobieren: <a class="bt-dashlink" href="artikel.html">Das Modell hinter dem Bundesliga-Tipp</a></p>
      </div>
      """


def build_page(src: str) -> str:
    page = src.replace('<meta name="dash-one-writer">\n', "").replace('<link rel="stylesheet" href="fonts.css">\n', "")
    # Die Website zeigt keine Anleitung zum Installieren, dafür den Link zum Artikel
    page, n = re.subn(r'<div class="bt-card" id="app-box">.*?</dl>\s*</div>\s*', ARTIKEL_KARTE, page, flags=re.S)
    assert n == 1, "App-Karte nicht gefunden"
    return HEAD + page.strip() + FOOT


ARTIKEL_HEAD = """<!doctype html>
<html lang="de">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="description" content="Fachartikel über das Modell hinter dem Bundesliga-Tipp: Poisson-Modell, xG, Form, Ausfälle, Wettmarkt, Tipp-Regel, Saisonsimulation und Testergebnisse.">
<meta name="theme-color" content="#c4122f">
<link rel="manifest" href="manifest.webmanifest">
<link rel="icon" href="icon.svg" type="image/svg+xml">
<link rel="apple-touch-icon" href="apple-touch-icon.png">
<link rel="stylesheet" href="fonts.css">
<style>
  @font-face { font-family: 'Noto Sans Math'; font-style: normal; font-weight: 400; font-display: swap; src: url('fonts/noto-sans-math.woff2') format('woff2'); }
  :root { color-scheme: light; padding-top: env(safe-area-inset-top, 0px); padding-bottom: env(safe-area-inset-bottom, 0px); }
  img { max-width: 100%; } [hidden] { display: none !important; }
  .kopf a.heim { color: inherit; text-decoration: none; }
  .kopf a.heim:hover { text-decoration: underline; text-underline-offset: 4px; }
</style>
"""


ARTIKEL_OHNE_DASHBOARD = [
    (", im Claude-Dashboard und auf der öffentlichen Website. Beide Seiten werden jede Nacht neu berechnet; die Website über "
     "eine GitHub Action, das Dashboard über eine geplante Aufgabe.",
     " und auf dieser Website, die jede Nacht über eine GitHub Action neu berechnet wird."),
    ("eigene Bilanz aus dem Vorhersage-Protokoll des Dashboards", "eigene Bilanz aus dem Vorhersage-Protokoll"),
    ("und das Dashboard zeigt die Chance", "und die Seite zeigt die Chance"),
    ("bevor sie ins Dashboard kam", "bevor sie auf die Seite kam"),
    ("Das Dashboard und die öffentliche Website rechnen jede Nacht selbst neu, die Website über eine GitHub Action.",
     "Die Website rechnet jede Nacht selbst neu, über eine GitHub Action."),
    ("sollte die Bilanz im Dashboard den gleitenden", "sollte die Bilanz auf der Seite den gleitenden"),
    ("(Daten für das Dashboard)", "(Daten für die Website)"),
    (", im Dashboard als Protokoll)", ")"),
    ("Dashboard und Website erledigen das jede Nacht automatisch", "die Website erledigt das jede Nacht automatisch"),
]


def build_artikel(src: str) -> str:
    """Artikel (artikel/index.html, für das Claude-Artifact gebaut) als eigenständige Seite der Website:
    eigener Kopf, Schriften lokal statt von Google, Heftkopf verlinkt zurück zur Startseite."""
    page = re.sub(r'<link rel="preconnect"[^>]*>\n', "", src)
    page, n = re.subn(r'<link rel="stylesheet" href="https://fonts.googleapis.com[^>]*>\n', "", page)
    assert n == 1, "Google-Fonts-Link im Artikel nicht gefunden"
    page = page.replace('<meta name="claude:viewport-fit-sides" content="cover">\n', "")
    for alt, neu in ARTIKEL_OHNE_DASHBOARD:
        assert page.count(alt) == 1, f"Artikeltext nicht gefunden: {alt[:50]}"
        page = page.replace(alt, neu)
    assert "Dashboard" not in re.sub(r"<style>.*?</style>", "", page, flags=re.S), "Artikel nennt noch das Dashboard"
    page = page.replace("--text: 'Archivo', system-ui", "--text: 'BT Archivo', 'Archivo', system-ui")
    page, n = re.subn(r'<div class="kopf-in wrap"><b>Bundesliga-Tipp</b>',
                      '<div class="kopf-in wrap"><a class="heim" href="./"><b>Bundesliga-Tipp</b></a>', page)
    assert n == 1, "Heftkopf im Artikel nicht gefunden"
    cut = page.index("</style>") + len("</style>")
    return ARTIKEL_HEAD + page[:cut] + "\n</head>\n<body>\n" + page[cut:].lstrip() + "\n</body>\n</html>\n"


def write_if_changed(path: Path, data: bytes) -> bool:
    if path.exists() and path.read_bytes() == data:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ziel")
    ap.add_argument("--export", default=str(HERE / "export"))
    ap.add_argument("--nur-daten", action="store_true")
    ap.add_argument("--nur-seite", action="store_true", help="data/ unverändert lassen (die aktualisiert die GitHub Action)")
    a = ap.parse_args()
    out = Path(a.ziel)
    changed = []
    import sys
    sys.path.insert(0, str(HERE))
    from bundesliga_tipp import write_site_data
    if not a.nur_seite:
        changed += write_site_data(out, Path(a.export))
    if not a.nur_daten:
        site = HERE / "site"
        files = {
            "modell/bundesliga_tipp.py": (HERE / "bundesliga_tipp.py").read_bytes(),   # Kopie für die GitHub Action
            "index.html": build_page((HERE / "dashboard" / "index.html").read_text("utf-8")).encode("utf-8"),
            "site.js": (site / "site.js").read_bytes(),
            "fonts.css": (site / "fonts.css").read_bytes(),
            "d3.min.js": (site / "d3.min.js").read_bytes(),
            "manifest.webmanifest": (site / "manifest.webmanifest").read_bytes(),
            "icon.svg": (site / "icon.svg").read_bytes(),
            "apple-touch-icon.png": (site / "apple-touch-icon.png").read_bytes(),
            "icon-512.png": (site / "icon-512.png").read_bytes(),
            "icon-192.png": (site / "icon-192.png").read_bytes(),
            "artikel.html": build_artikel((HERE / "artikel" / "index.html").read_text("utf-8")).encode("utf-8"),
            ".nojekyll": b"",
        }
        # Service Worker: Version aus dem Inhalt, damit Browser neue Seiten-Versionen sicher übernehmen
        ver = hashlib.sha256(files["index.html"] + files["site.js"] + files["fonts.css"]).hexdigest()[:12]
        files["sw.js"] = (site / "sw.js").read_text("utf-8").replace("__VERSION__", ver).encode("utf-8")
        files["fonts/OFL-Archivo.txt"] = (site / "fonts" / "OFL-Archivo.txt").read_bytes()
        files["fonts/OFL-NotoSansMath.txt"] = (site / "fonts" / "OFL-NotoSansMath.txt").read_bytes()
        files["LICENSE-Phosphor.txt"] = (site / "LICENSE-Phosphor.txt").read_bytes()
        for f in (site / "fonts").glob("*.woff2"):
            files[f"fonts/{f.name}"] = f.read_bytes()
        for rel, data in files.items():
            if write_if_changed(out / rel, data):
                changed.append(rel)
    print("geändert:", ", ".join(changed) if changed else "nichts")


if __name__ == "__main__":
    main()
