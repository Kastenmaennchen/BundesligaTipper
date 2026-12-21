#!/usr/bin/env python3
"""Baut den Artikel artikel/index.html aus der Vorlage artikel/vorlage.html:
Formeln (\\( … \\) und \\[ … \\]) werden mit KaTeX zu MathML, Platzhalter {{ABB:name}} zu SVG-Diagrammen
aus daten/artikel_zahlen.json (artikel_daten.py), {{WERT:name}} zu Zahlen.

    NODE_PATH=<ordner mit node_modules/katex> python artikel_bauen.py
"""
import html
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bundesliga_tipp as b  # noqa: E402

Z = json.loads((b.DATA_DIR / "artikel_zahlen.json").read_text("utf-8"))


def de(x, nd=3):
    return f"{x:.{nd}f}".replace(".", ",")


def saison(s):
    return f"{str(s)[2:]}/{str(s + 1)[2:]}"


# ------------------------------------------------------------------ Diagramme

def abb_saisons(schmal=False):
    """Log-Loss je Saison: Modell, Markt, Mischung (Punkte mit Linien), y von 0,93 bis 1,01."""
    S = sorted(Z["saisons"], key=int)
    W, H, L, R, T, B = (380, 360, 46, 30, 64, 58) if schmal else (720, 330, 58, 150, 18, 58)
    y0, y1 = 0.93, 1.01
    xs = {s: L + (W - L - R) * i / (len(S) - 1) for i, s in enumerate(S)}
    def Y(v):
        return T + (H - T - B) * (y1 - v) / (y1 - y0)
    sid = "abb-saisons-t" + ("-n" if schmal else "")
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-labelledby="{sid}" class="chart {"chart-n n" if schmal else "chart-w"}">',
           f'<title id="{sid}">Log-Loss je Saison für Modell, Wettmarkt und Mischung</title>']
    for v in (0.94, 0.96, 0.98, 1.00):
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" class="grid"/>')
        out.append(f'<text x="{L - 8}" y="{Y(v) + 4:.1f}" class="tick" text-anchor="end">{de(v, 2)}</text>')
    for s in S:
        n = Z["saisons"][s]["spiele"]
        out.append(f'<text x="{xs[s]:.1f}" y="{H - B + 22}" class="tick" text-anchor="middle">{saison(int(s))}</text>')
        out.append(f'<text x="{xs[s]:.1f}" y="{H - B + 40}" class="tick dim" text-anchor="middle">{n}{"" if schmal else " Spiele"}</text>')
    reihen = (("modell", "Modell allein", "s-modell"), ("markt", "Markt allein", "s-markt"), ("mischung", "Mischung 50 %", "s-misch"))
    for key, name, cls in reihen:
        pts = " ".join(f"{xs[s]:.1f},{Y(Z['saisons'][s][key]):.1f}" for s in S)
        out.append(f'<polyline points="{pts}" class="line {cls}"/>')
        for s in S:
            out.append(f'<circle cx="{xs[s]:.1f}" cy="{Y(Z["saisons"][s][key]):.1f}" r="4.5" class="dot {cls}">'
                       f'<title>{name}, {saison(int(s))}: {de(Z["saisons"][s][key], 4)}</title></circle>')
    if schmal:
        for k, (key, name, cls) in enumerate(reihen):
            x0 = 10 + k * 118
            out.append(f'<circle cx="{x0 + 5}" cy="14" r="5" class="dot {cls}"/>')
            out.append(f'<text x="{x0 + 15}" y="19" class="lab {cls}">{name.replace(" allein", "").replace(" 50 %", " (50 %)").replace(" (50 %)", "")}</text>')
        out.append(f'<text x="{L}" y="{T - 14}" class="tick dim">Log-Loss, kleiner ist besser</text>')
        out.append("</svg>")
        return "\n".join(out)
    # Beschriftung am rechten Ende, Abstände gegen Überlappung
    last = S[-1]
    ys = sorted(((Y(Z["saisons"][last][k]), n, c) for k, n, c in reihen))
    prev = -99
    for y, n, c in ys:
        y = max(y, prev + 16)
        prev = y
        out.append(f'<text x="{W - R + 14}" y="{y + 4:.1f}" class="lab {c}">{n}</text>')
    out.append(f'<text x="{L}" y="{T - 4}" class="tick dim">Log-Loss (1X2), kleiner ist besser</text>')
    out.append("</svg>")
    return "\n".join(out)


def abb_kalibrierung(schmal=False):
    K = Z["kalibrierung"]
    W, H, L, R, T, B = (360, 360, 50, 14, 18, 50) if schmal else (460, 420, 58, 18, 18, 52)
    def X(v):
        return L + (W - L - R) * v
    def Y(v):
        return T + (H - T - B) * (1 - v)
    sid = "abb-kal-t" + ("-n" if schmal else "")
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-labelledby="{sid}" class="chart chart-sq {"chart-n n" if schmal else "chart-w"}">',
           f'<title id="{sid}">Kalibrierung: vorhergesagte gegen eingetretene Häufigkeit</title>']
    for v in (0, 0.2, 0.4, 0.6, 0.8, 1.0):
        out.append(f'<line x1="{X(0)}" x2="{X(1)}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" class="grid"/>')
        out.append(f'<line x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{Y(0)}" y2="{Y(1)}" class="grid"/>')
        out.append(f'<text x="{L - 8}" y="{Y(v) + 4:.1f}" class="tick" text-anchor="end">{round(v * 100)}{"" if schmal else "&#160;%"}</text>')
        if not (schmal and v in (0.2, 0.6)):
            out.append(f'<text x="{X(v):.1f}" y="{Y(0) + 20}" class="tick" text-anchor="middle">{round(v * 100)}{"" if schmal else "&#160;%"}</text>')
    out.append(f'<line x1="{X(0)}" y1="{Y(0)}" x2="{X(1)}" y2="{Y(1)}" class="diag"/>')
    for k in K:
        p, o, n = k["vorhergesagt"], k["eingetreten"], k["n"]
        se = 1.96 * math.sqrt(max(p * (1 - p), 1e-4) / n)
        out.append(f'<line x1="{X(p):.1f}" x2="{X(p):.1f}" y1="{Y(min(o + se, 1)):.1f}" y2="{Y(max(o - se, 0)):.1f}" class="err"/>')
        r = 3 + 2.2 * math.sqrt(n / 100)
        out.append(f'<circle cx="{X(p):.1f}" cy="{Y(o):.1f}" r="{r:.1f}" class="dot s-misch">'
                   f'<title>vorhergesagt {de(p * 100, 1)} %, eingetreten {de(o * 100, 1)} % (n = {n})</title></circle>')
    out.append(f'<text x="{(X(0) + X(1)) / 2:.1f}" y="{H - 8}" class="tick dim" text-anchor="middle">vorhergesagt{" (%)" if schmal else "e Wahrscheinlichkeit"}</text>')
    out.append(f'<text x="{L + 6}" y="{T + 14}" class="tick dim">eingetreten{" (%)" if schmal else "e Häufigkeit"}</text>')
    out.append("</svg>")
    return "\n".join(out)


def abb_zeit(schmal=False):
    xi = b.XI_GRID[0]
    W, H, L, R, T, B = (380, 250, 46, 14, 18, 50) if schmal else (720, 250, 58, 24, 18, 46)
    tmax = 1900
    def X(t):
        return L + (W - L - R) * t / tmax
    def Y(v):
        return T + (H - T - B) * (1 - v)
    sid = "abb-zeit-t" + ("-n" if schmal else "")
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-labelledby="{sid}" class="chart {"chart-n n" if schmal else "chart-w"}">',
           f'<title id="{sid}">Gewicht eines Spiels nach seinem Alter</title>']
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" class="grid"/>')
        out.append(f'<text x="{L - 8}" y="{Y(v) + 4:.1f}" class="tick" text-anchor="end">{de(v, 2)}</text>')
    for j in range(6):
        t = 365.25 * j
        lab = str(j) if schmal else f'{j} {"Jahr" if j == 1 else "Jahre"}'
        out.append(f'<text x="{X(t):.1f}" y="{H - B + 20}" class="tick" text-anchor="middle">{lab}</text>')
    if schmal:
        out.append(f'<text x="{(L + W - R) / 2:.1f}" y="{H - 6}" class="tick dim" text-anchor="middle">Alter des Spiels in Jahren</text>')
    pts = " ".join(f"{X(t):.1f},{Y(math.exp(-xi * t)):.1f}" for t in range(0, tmax + 1, 20))
    out.append(f'<polyline points="{pts}" class="line s-misch"/>')
    th = math.log(2) / xi
    out.append(f'<line x1="{X(th):.1f}" x2="{X(th):.1f}" y1="{Y(0.5):.1f}" y2="{Y(0)}" class="guide"/>')
    out.append(f'<line x1="{L}" x2="{X(th):.1f}" y1="{Y(0.5):.1f}" y2="{Y(0.5):.1f}" class="guide"/>')
    out.append(f'<circle cx="{X(th):.1f}" cy="{Y(0.5):.1f}" r="4.5" class="dot s-misch"/>')
    out.append(f'<text x="{X(th) + 10:.1f}" y="{Y(0.5) - 10:.1f}" class="lab">{"" if schmal else "Halbwertszeit "}{round(th)} Tage</text>')
    out.append("</svg>")
    return "\n".join(out)


def abb_ergebnisse(schmal=False):
    E = Z["ergebnisse"]
    n = Z["n"]
    W, rowh, L, R = (380, 28, 48, 66) if schmal else (720, 26, 52, 70)
    H = rowh * len(E) + 10
    mx = max(E.values())
    sid = "abb-erg-t" + ("-n" if schmal else "")
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-labelledby="{sid}" class="chart {"chart-n n" if schmal else "chart-w"}">',
           f'<title id="{sid}">Häufigste Endergebnisse 2022/23 bis 2026/27</title>']
    for i, (k, v) in enumerate(E.items()):
        y = 5 + i * rowh
        h, a = (int(x) for x in k.split(":"))
        cls = "s-heim" if h > a else "s-remis" if h == a else "s-gast"
        w = (W - L - R) * v / mx
        out.append(f'<text x="{L - 10}" y="{y + 17}" class="tick strong" text-anchor="end">{k}</text>')
        out.append(f'<rect x="{L}" y="{y + 4}" width="{w:.1f}" height="{rowh - 9}" class="bar {cls}" rx="2"/>')
        out.append(f'<text x="{L + w + 8:.1f}" y="{y + 17}" class="tick">{de(100 * v / n, 1)}&#160;%</text>')
    out.append("</svg>")
    return "\n".join(out)


def beispiel():
    """Dortmund – Leverkusen (11. Spieltag 2026/27): erwartete Tore laut Mischung und Markt → Modell.
    Eingefroren in daten/artikel_beispiel.json, sobald einmal berechnet (das Spiel ist danach gespielt)."""
    fest = b.DATA_DIR / "artikel_beispiel.json"
    if fest.exists():
        return json.loads(fest.read_text("utf-8"))
    site = HERE.parent / "data" / "prognosen.json"
    rows = json.loads(site.read_text("utf-8"))["rows"]
    r = next(x for x in rows if x["heim"] == "Dortmund" and x["gast"] == "Leverkusen")
    p = (r["markt_heim"] / 100, r["markt_remis"] / 100, r["markt_gast"] / 100)
    s = sum(p)
    lk, mk = b.markt_tore(tuple(v / s for v in p))
    lb, mb = r["xg_heim"], r["xg_gast"]
    lm, mm = lb * lb / lk, mb * mb / mk
    return {"heim": r["heim"], "gast": r["gast"], "spieltag": r["spieltag"], "modell": [round(lm, 3), round(mm, 3)],
            "markt": [round(lk, 3), round(mk, 3)], "quelle": r["markt_quelle"], "tipp": r["tipp"],
            "p": [r["p_heim"], r["p_remis"], r["p_gast"]], "rho": -0.074}


# ------------------------------------------------------------------ Bauen

def main():
    src = (HERE / "artikel" / "vorlage.html").read_text("utf-8")
    ex = beispiel()
    abb = {k: f() + "\n" + f(True) for k, f in (("saisons", abb_saisons), ("kalibrierung", abb_kalibrierung),
                                                   ("zeit", abb_zeit), ("ergebnisse", abb_ergebnisse))}
    src = re.sub(r"\{\{ABB:(\w+)\}\}", lambda m: abb[m.group(1)], src)
    werte = {"beispiel": json.dumps(ex, ensure_ascii=False)}
    src = re.sub(r"\{\{WERT:(\w+)\}\}", lambda m: werte[m.group(1)], src)
    # Formeln
    teile = list(re.finditer(r"\\\[(.+?)\\\]|\\\((.+?)\\\)", src, flags=re.S))
    items = []
    for m in teile:
        tex = (m.group(1) if m.group(1) is not None else m.group(2)).strip()
        if m.group(1) is not None and "|||" in tex:
            w, nrw = (x.strip() for x in tex.split("|||"))
            items += [[w, True], [nrw, True]]
        else:
            items.append([tex, m.group(1) is not None])
    res = subprocess.run(["node", str(HERE / "artikel" / "mathml.js")], input=json.dumps(items), capture_output=True,
                         text=True, env=dict(os.environ), check=False)
    if res.returncode != 0:
        sys.exit(res.stderr)
    ml = json.loads(res.stdout)
    ml = [re.search(r"<math.*</math>", x, flags=re.S).group(0) for x in ml]
    out, pos, k = [], 0, 0
    for m in teile:
        out.append(src[pos:m.start()])
        tex = m.group(1) if m.group(1) is not None else m.group(2)
        if m.group(1) is not None and "|||" in tex:
            out.append(f'<div class="formel"><div class="fw">{ml[k]}</div><div class="fn">{ml[k + 1]}</div></div>')
            k += 2
        elif m.group(1) is not None:
            out.append(f'<div class="formel">{ml[k]}</div>')
            k += 1
        else:
            out.append(f'<span class="fm">{ml[k]}</span>')
            k += 1
        pos = m.end()
    out.append(src[pos:])
    page = "".join(out)
    (HERE / "artikel" / "index.html").write_text(page, "utf-8")
    print(f"artikel/index.html: {len(page) // 1024} KB, {len(items)} Formeln, Beispiel {ex['heim']}–{ex['gast']}: "
          f"Modell {ex['modell']}, Markt {ex['markt']}")


if __name__ == "__main__":
    main()
