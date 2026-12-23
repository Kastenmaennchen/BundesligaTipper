# Bundesliga-Tipp – Entwicklung

Quellen und Testskripte. Die Website im Hauptordner und `modell/bundesliga_tipp.py` werden von hier gebaut:

- Seite, Artikel und Programmkopie erneuern: `python site_build.py .. --nur-seite`
- Artikel aus der Vorlage bauen: `npm install katex@0.16.11`, dann `NODE_PATH=node_modules python artikel_bauen.py`
- Spieldaten und Zwischenspeicher liegen in `daten/` und werden nicht mitversioniert. Das Programm lädt sie beim ersten
  Lauf neu; die Quoten-CSVs (`daten/footballdata/D1_<saison>.csv`) stammen von football-data.co.uk.


Sagt die Spiele des nächsten Bundesliga-Spieltags voraus:
- Gewinnwahrscheinlichkeit in % (Heimsieg / Unentschieden / Auswärtssieg)
- das **wahrscheinlichste Endergebnis** (plus die zwei nächstwahrscheinlichen)
- einen **Tipp passend zur Tendenz** (das beste Ergebnis innerhalb des wahrscheinlichsten Ausgangs, ideal fürs Tippspiel)
- erwartete Tore beider Teams

Die Ausgabe erscheint im Terminal und als Seite `vorhersage.html`.

## Installation (einmalig)

1. Python 3.10 oder neuer installieren (https://www.python.org).
2. Im Ordner ausführen:
   ```
   pip install -r requirements.txt
   ```

## Benutzung

Windows: Doppelklick auf `start_windows.bat`. Mac/Linux: `./start_mac_linux.sh`.

Oder direkt:
```
python bundesliga_tipp.py                 # nächster Spieltag der 1. Liga
python bundesliga_tipp.py --spieltag 15   # bestimmter Spieltag
python bundesliga_tipp.py --liga bl2      # 2. Bundesliga
python bundesliga_tipp.py --tabelle       # zusätzlich Angriffs-/Abwehrstärken aller Teams
python bundesliga_tipp.py --tune          # Modell-Optimierung erzwingen und Details zeigen
python bundesliga_tipp.py --offline       # ohne Internet, mit gespeicherten Daten
```

**Am besten startest du das Programm vor jedem Spieltag einmal**, damit es mit den
neuesten Ergebnissen trainiert und deine Tipps protokolliert.

## Wie lernt das Modell?

1. **Neue Ergebnisse → neues Training.** Bei jedem Start lädt das Programm alle Ergebnisse
   (1. und 2. Bundesliga, laufende und drei vergangene Saisons) von OpenLigaDB und berechnet
   für jedes Team eine Angriffs- und eine Abwehrstärke neu. Neuere Spiele zählen dabei stärker.
2. **Selbstoptimierung.** Sobald ein neuer Spieltag abgeschlossen ist, testet das Programm
   verschiedene Einstellungen (wie schnell alte Spiele „vergessen“ werden, wie stark Werte
   geglättet werden). Dafür sagt es die letzten 12 Spieltage nachträglich „blind“ voraus,
   als wären sie noch nicht gespielt, und übernimmt die Einstellung, die am besten getroffen hätte.
3. **Eigene Bilanz.** Jede Vorhersage vor Anpfiff wird in `daten/vorhersagen.json` gespeichert.
   Nach dem Spiel vergleicht das Programm Tipp und Ergebnis und zeigt die Trefferquote an.

Das Modell ist ein Dixon-Coles-Poisson-Modell, ein bewährter statistischer Standard für
Fußballergebnisse. Aufsteiger werden über ihre Spiele in der 2. Liga eingeschätzt.

## Welche Daten einfließen

- **Ergebnisse** (OpenLigaDB): 1. und 2. Bundesliga, laufende und drei vergangene Saisons.
- **Spielstatistik** (ESPN, 1. Bundesliga, laufende und vorherige Saison): Schüsse, Schüsse aufs Tor,
  Ballbesitz, Pässe, Tacklings, Ballgewinne, Fouls.
- **xG**: aus den Schüssen geschätzt (Tore je Schuss aufs Tor, Elfmeter 0,76), weil keine frei
  abrufbare Quelle echte xG-Werte liefert. Die Teamstärke wird aus einer Mischung von xG und Toren
  gelernt; xG zählt dabei 50–80 % (per Backtest gewählt).
- **Form-Index** je Team aus den letzten 6 Spielen: xG-Differenz 50 %, Schussdifferenz 20 %,
  Ballbesitz 12,5 %, Pressing (PPDA, angenähert als gegnerische Pässe je eigener Defensivaktion) 12,5 %,
  Tabellenplatz 5 %. Wie stark die Form-Differenz zweier Teams die erwarteten Tore verschiebt,
  lernt das Modell aus den Daten.
- **Wettquoten**: die erwarteten Tore sind zur Hälfte aus den Quoten abgeleitet (Marktdurchschnitt
  mit Über/Unter 2,5 von football-data.co.uk, sonst Bet365/DraftKings über ESPN). Im Test an 1.312
  Spielen seit 2022/23 genauer als Modell oder Markt allein (`quoten_test.py`).
- **Heimvorteil je Team**: aus den eigenen Heimspielen (neuere zählen mehr), stark zum
  Ligaschnitt geglättet, weil ein ungeglätteter Wert im Backtest schlechter vorhersagte.

## Was ist realistisch?

Fußball hat viel Zufall. Gute Modelle (auch die der Wettanbieter) treffen die Tendenz in
etwa 50–55 % der Fälle und das exakte Ergebnis in etwa 10 %. Das „wahrscheinlichste Ergebnis“
ist oft 1:1, weil sich die Wahrscheinlichkeit bei einem Favoriten auf viele Siegergebnisse
(1:0, 2:0, 2:1, 3:1 …) verteilt. Deshalb gibt es zusätzlich den „Tipp passend zur Tendenz“.

Verletzungen, Trainerwechsel oder Spiele in anderen Wettbewerben kennt das Modell nicht direkt;
über die Wettquoten fließen sie aber zum Teil ein. Sperren und fehlende Stammspieler erkennt es aus
den letzten Aufstellungen.

## Getestet, aber nicht übernommen (`verbesserung_test.py`, November 2026)

Walk-Forward an 1.312 Spielen, Auswahl 2022/23–2024/25, Prüfung 2025/26–2026/27. Übernommen wird nur,
was in beiden Teilen besser ist. Kein Kandidat hat das geschafft:

| Idee | Auswahl | Prüfung |
|---|---|---|
| Pinnacle oder Bet365 statt Marktdurchschnitt | ±0,0005 Log-Loss | ±0,0003 |
| Schlussquoten statt Freitagsquoten | −0,001 | −0,001 ± 0,002 (bräuchte Läufe kurz vor Anpfiff) |
| asiatisches Handicap zusätzlich | 0,000 | −0,001; Tipp-Punkte −0,008 |
| Marktanteil 60–80 % und neue Kalibrierung | −0,003 bis −0,005 | +0,002 (schlechter) |
| bivariate Poisson / negative Binomialverteilung | −0,001 | +0,001 bis +0,002 (schlechter) |
| neue Tipp-Regel (Nähe, Spreizung, Remis, gleiche Tipps) | +0,03 Punkte/Spiel | −0,01 bis −0,04 |
| Tipp nach erwarteten Punkten | +0,01 bis +0,02 | −0,04 ± 0,03 |
| Ruhetage und Europapokal (`europa_daten.py`) | −0,002 | +0,0007 (schlechter) |
| dynamisches Bayes-Modell (`bayes_modell.py`, `bayes_test.py`), allein | +0,003 | +0,004 (schlechter) |
| Mischung Dixon-Coles + Bayes (25–50 %), mit Quoten | 0,000 bis −0,001 | +0,0003 bis +0,003; Tipp-Punkte −0,02 |

**Übernommen (Dezember 2026, `platz_test.py`):** Die Saisonsimulation (Meister, Relegation, Abstieg) lernt die
Teamstärke nur aus Toren statt zur Hälfte aus xG. Getestet an 2022/23–2025/26 zu je acht Zeitpunkten: RPS über die
Plätze 0,0633 statt 0,0652, Abstieg-Brier 0,0408 statt 0,0453, in allen vier Saisons besser. Spreizen der Stärken,
weniger Glättung oder geringer gewichtete Vorsaisons brachten nichts Verlässliches.

**Regel der Tipprunde (Dezember 2026, `regel_test.py`):** Je Spieltag höchstens sechs gleiche Ergebnisse, wobei
2:1 und 1:2 als gleich zählen; schon abgegebene Tipps eines angefangenen Spieltags zählen mit. Gegenüber der früheren
Zählung ändern sich 68 von 1.312 Tipps, die Punkte je Spiel praktisch nicht (−0,005 ± 0,009).

**Nachprüfung der Wettquoten (19. Dezember 2026, `quoten_nachpruefung.py`):** Walk-Forward mit dem aktuellen Programm an
1.341 Spielen mit Quoten (2022/23 bis 14. Spieltag 2026/27). Mischung 50 % gegen Modell allein: Log-Loss −0,0111 ± 0,0024
über alle Spiele, besser in vier von fünf Saisons; in der laufenden Saison (117 Spiele) +0,0059 ± 0,0114, also im Rahmen des
Zufalls. Tipp-Punkte +0,014 ± 0,018. Die Quoten bleiben drin; über den Anteil wird frühestens nach der Hinrunde neu entschieden.

**Vier weitere Ideen (21. Dezember 2026), nichts übernommen.** Auswahl 2022/23–2024/25, Prüfung 2025/26–2026/27:

| Idee | Skript | Auswahl | Prüfung |
|---|---|---|---|
| Prognosen über 80 % um 15 % zur Grundhäufigkeit ziehen | `lage_test.py` | −0,0015 ± 0,0020 | −0,0029 ± 0,0029 (Richtung stimmt, aber nicht größer als die Unsicherheit; am Saisonende erneut prüfen) |
| mehr Markt zu Saisonbeginn (bis Spieltag 11: 100 %) | `lage_test.py` | −0,0036 ± 0,0019 | +0,0039 ± 0,0033 (schlechter) |
| mehr Markt bei Aufsteigern (75 %) | `lage_test.py` | −0,0019 ± 0,0009 | −0,0004 ± 0,0012 |
| Lauf kurz vor Anpfiff: echte Startelf + Schlussquoten | `spaet_test.py` | −0,0002 ± 0,0014 | −0,0015 ± 0,0020; Tipp-Punkte −0,05 ± 0,02 |

Tipp-Regel für andere Punkteschemata (`punkteschema_test.py`): Bei 4/3/2 und 3/2/1 bringt ein eigens abgestimmter Tipp nichts
(−0,003 bis −0,006 ± 0,012 bis 0,019 Punkte je Spiel); bei Schemata, die fast nur exakte Treffer belohnen, +0,02 bis +0,03 ± 0,02.

**Elo-Modell (23. Dezember 2026, `elo_modell.py`, `elo_test.py`), nicht übernommen.** Eigene Elo-Werte aus allen Spielen der
1. und 2. Bundesliga seit 2010/11 (Ergebnis-CSVs `D1_*`, `D2_*` von football-data.co.uk nach `daten/elo/`), daraus erwartete Tore per
Poisson-Regression. Unterschied zum heutigen Stand (Modell 50 % + Markt 50 %), Prüfung 2025/26 bis 14. Spieltag 2026/27 (432 Spiele):

| Variante | Log-Loss | Tendenz | exakt | Punkte je Spiel |
|---|---|---|---|---|
| heute: Modell 50, Markt 50 | 0,9555 | 57,4 % | 10,4 % | 1,488 |
| Modell allein | +0,0055 ± 0,0042 | 56,5 % | 11,1 % | −0,01 ± 0,03 |
| Elo allein | +0,0148 ± 0,0071 | 53,7 % | 10,6 % | −0,08 ± 0,04 |
| Elo 50, Modell 50 | +0,0072 ± 0,0049 | 55,6 % | 9,5 % | −0,07 ± 0,03 |
| Elo 50, Markt 50 | +0,0050 ± 0,0046 | 54,9 % | 8,1 % | −0,09 ± 0,03 |
| Elo 25, Modell 25, Markt 50 | +0,0013 ± 0,0023 | 56,2 % | 8,6 % | −0,06 ± 0,02 |
| Elo 10, Modell 40, Markt 50 (beste nach Auswahl bei 50 % Markt) | +0,0002 ± 0,0009 | 56,7 % | 10,0 % | −0,02 ± 0,01 |

Die erwartete Tordifferenz des Elo-Modells korreliert mit 0,93 mit dem jetzigen Modell und mit 0,94 mit dem Markt; es bringt also kaum
eigene Information.

## Dateien

- `bundesliga_tipp.py`: das Programm
- `*_test.py`: die Tests an vergangenen Saisons, mit denen jede Einstellung gewählt wurde
- `artikel/`: Fachartikel zum Modell (`vorlage.html`); bauen mit `python artikel_daten.py` (Zahlen) und `NODE_PATH=<node_modules mit katex> python artikel_bauen.py` → `artikel/index.html`
- `daten/cache/`: heruntergeladene Spieldaten
- `daten/parameter.json`: aktuell gelernte Modelleinstellungen und Backtest-Ergebnis
- `daten/vorhersagen.json`: Protokoll aller Vorhersagen und Ergebnisse
