"""Dynamisches Bayes-Modell für Torerwartungen (Poisson, Teamstärken als Zufallsspaziergang).

Zustand: Angriff und Abwehr je Team, Ligaschnitt (1./2. Liga) und Heimvorteil – jeweils mit
Normalverteilung (Mittelwert m, Kovarianz P). Zeitlich: die Stärken dürfen sich bewegen (Varianz
wächst je Tag um Q_TAG, zur neuen Saison zusätzlich um Q_SAISON; dazu werden sie ein Stück zum
Ligaschnitt zurückgezogen). Beobachtung: Tore bzw. Mischung aus Toren und xG eines Tages, Poisson-
Likelihood. Update per Laplace-Näherung (Newton bis zum Maximum der a-posteriori-Dichte).
Prognose: log λ ~ N(η, v) → E[λ] = exp(η + v/2).
"""
import math
from datetime import datetime

import numpy as np


class BayesDynamisch:
    def __init__(self, q_tag=0.0002, q_saison=0.01, zurueck=0.85, s0=0.3, wxg=0.5, unsicher=1.0, ligen=("bl1", "bl2")):
        self.q_tag, self.q_saison, self.zurueck, self.s0, self.wxg = q_tag, q_saison, zurueck, s0, wxg
        self.unsicher = unsicher   # 1 = Erwartungswert über die Unsicherheit, 0 = nur Mittelwert der Stärken
        self.ligen = list(ligen)

    # Parameter-Vektor: [att(n), def(n), liga(nl), heim]
    def _init(self, teams):
        self.idx = {t: i for i, t in enumerate(teams)}
        n, nl = len(teams), len(self.ligen)
        self.n, self.dim = n, 2 * n + nl + 1
        self.m = np.zeros(self.dim)
        self.m[2 * n:2 * n + nl] = math.log(1.4)
        self.m[-1] = 0.25
        var = np.full(self.dim, self.s0 ** 2)
        var[2 * n:2 * n + nl] = 0.2 ** 2
        var[-1] = 0.1 ** 2
        self.P = np.diag(var)
        self.t, self.saison = None, None

    def _zeit(self, t: datetime, saison: int):
        """Varianz der Teamstärken wachsen lassen bis Zeitpunkt t (neue Saison: Sprung + Rückzug)."""
        n = self.n
        if self.t is not None:
            tage = max((t - self.t).total_seconds() / 86400, 0.0)
            add = np.zeros(self.dim)
            add[:2 * n] = self.q_tag * tage
            add[2 * n:] = 0.02 * self.q_tag * tage
            if saison != self.saison:
                add[:2 * n] += self.q_saison
                # zum Schnitt zurückziehen: m ← c·m, P ← c²·P für die Teamstärken
                c = np.ones(self.dim)
                c[:2 * n] = self.zurueck
                self.m = c * self.m
                self.P = self.P * np.outer(c, c)
            self.P = self.P + np.diag(add)
        self.t, self.saison = t, saison

    def _zeilen(self, m):
        n = self.n
        li = 2 * n + self.ligen.index(m.league)
        h, a = self.idx[m.home_id], self.idx[m.away_id]
        jh = np.zeros(self.dim)
        jh[[h, n + a, li, self.dim - 1]] = 1.0
        ja = np.zeros(self.dim)
        ja[[a, n + h, li]] = 1.0
        return jh, ja

    def _update(self, spiele, xg):
        J, y = [], []
        for m in spiele:
            jh, ja = self._zeilen(m)
            hg, ag = float(m.hg), float(m.ag)
            if xg is not None and m.id in xg and self.wxg > 0:
                xh, xa = xg[m.id]
                hg, ag = self.wxg * xh + (1 - self.wxg) * hg, self.wxg * xa + (1 - self.wxg) * ag
            J += [jh, ja]
            y += [hg, ag]
        J, y = np.array(J), np.array(y)
        L0 = np.linalg.inv(self.P)
        th = self.m.copy()
        for _ in range(8):
            eta = J @ th
            r = np.exp(eta)
            g = J.T @ (y - r) - L0 @ (th - self.m)
            H = L0 + (J.T * r) @ J
            step = np.linalg.solve(H, g)
            th = th + step
            if np.abs(step).max() < 1e-6:
                break
        r = np.exp(J @ th)
        H = L0 + (J.T * r) @ J
        self.m, self.P = th, np.linalg.inv(H)
        self.P = (self.P + self.P.T) / 2

    def erwartung(self, m, t=None):
        """(λ, μ) als Erwartungswert über die Unsicherheit der Stärken; t = Anpfiff (Varianz bis dahin)."""
        if m.home_id not in self.idx or m.away_id not in self.idx:
            return None
        extra = 0.0
        if t is not None and self.t is not None:
            extra = self.q_tag * max((t - self.t).total_seconds() / 86400, 0.0)
        jh, ja = self._zeilen(m)
        out = []
        for j, k in ((jh, 2), (ja, 2)):
            eta = float(j @ self.m)
            v = float(j @ self.P @ j) + extra * k
            out.append(math.exp(eta + self.unsicher * v / 2))
        return tuple(out)

    def laufen(self, matches, xg=None, vorhersagen=None):
        """Filter über alle beendeten Spiele (chronologisch, je Kalendertag ein Update).
        vorhersagen: Liste (zeitpunkt, [Spiele]) – vor jedem Zeitpunkt werden die Prognosen
        für diese Spiele mit dem Stand davor berechnet. Rückgabe {match_id: (λ, μ)}."""
        fertig = sorted((m for m in matches if m.finished and m.league in self.ligen), key=lambda m: m.kickoff)
        teams = sorted({m.home_id for m in matches} | {m.away_id for m in matches})
        self._init(teams)
        punkte = sorted(vorhersagen or [], key=lambda x: x[0])
        out, k, i = {}, 0, 0
        while i < len(fertig) or k < len(punkte):
            if k < len(punkte) and (i >= len(fertig) or punkte[k][0] <= fertig[i].kickoff):
                t, spiele = punkte[k]
                for m in spiele:
                    e = self.erwartung(m, m.kickoff)
                    if e:
                        out[m.id] = e
                k += 1
                continue
            tag = fertig[i].kickoff.date()
            ende = punkte[k][0] if k < len(punkte) else None
            batch = []
            while i < len(fertig) and fertig[i].kickoff.date() == tag and (ende is None or fertig[i].kickoff < ende):
                batch.append(fertig[i])
                i += 1
            self._zeit(batch[0].kickoff, batch[0].season)
            self._update(batch, xg)
        return out
