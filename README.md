# Die Welt ändert sich: Bandits ohne feste Regeln – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-bandit-wandel-demo.streamlit.app/)**

Fünftes Stück der Reihe „Bandits: Entscheiden, während man lernt“ in der „Konzepte“-Linie der Website „Sebastian Hanisch – Operations Research und Machine Learning“.
Die Wurzel ist die Demo [Bandit](https://sebastianhanisch-bandit-demo.streamlit.app/); das Vehikel sind dieselben **Ladestationen** eines Lagerroboters, hier mit Erfolgswahrscheinlichkeiten, die sich ändern. Das Stück steht für sich.

## Warum dieses Problem

Alle üblichen Bandit-Verfahren setzen voraus, dass die Erfolgswahrscheinlichkeiten fest sind. In der Praxis ändern sie sich. Der naheliegende Rat ist „alte Beobachtungen vergessen“: Gleitfenster, Abzinsung oder Neustart.
Die Demo misst, wann das hilft, wie lang das Gedächtnis sein muss und was passiert, wenn der Wandel an der gewählten Station gar nicht zu sehen ist.

Kurz: **Wer bei Wandel gewinnt, hängt an der Zahl der Sprünge und an der Einstellung.** Ein Neustart nach Erkennung liegt mit Schwelle h = 8 und Toleranz δ = 0,1 bei 1 bis 10 Sprüngen in 10 000 Runden weit vorn, bei 30 und 100 nicht mehr. Mit h = 4 verliert er schon bei 1 und 3 Sprüngen. Die Abstimmung verschwindet also nicht, sie wandert von der Gedächtnislänge τ zur Toleranz δ und zur Schwelle h des Detektors.

## Modell

* **Welt:** *K* = 5 Stationen mit Bernoulli-Erträgen, *T* = 10 000 Runden. Zu Beginn und nach jedem Sprung liegt die beste Station 0,2 über der zweitbesten; bei Drift gilt das nur zu Beginn.
* **Sprünge:** *U* = 0, 1, 3, 10, 30 oder 100 Zeitpunkte, an denen alle Raten neu gezogen werden; die neue beste Station ist immer eine andere. Die Sprungzeiten sind ineinander verschachtelt (die ersten *U* aus derselben Folge).
* **Drift:** jede Rate läuft als Irrfahrt mit σ = 0,001, 0,003, 0,01 oder 0,03 je Runde, an 0,05 und 0,95 reflektiert. Im Mittel wechselt die beste Station dabei 9, 79, 308 bzw. 893-mal je Lauf.
* **Nachbau** nach dem Text des Simulationsbeispiels von Garivier und Moulines (*K* = 3, Station 3 steigt von Runde 3000 bis 4999 von 0,4 auf 0,9; die beste Station liegt anfangs nur 0,1 über der zweitbesten) und zwei eigene Versuche mit einem einzigen Sprung: **verdeckt** (eine andere Station steigt auf den bisher besten Wert + 0,2, die alte beste bleibt wie sie war) und **sichtbar** (dieselbe Zeit und Station, aber sie tauscht den Wert mit der alten besten).
* **Verfahren:** Thompson und UCB1 (ohne Vergessen); SW-UCB und D-UCB (Gleitfenster, Abzinsung; ξ = 0,6); SW-Thompson (eigene Übertragung) und D-Thompson (abgezinstes Thompson Sampling, siehe Literatur); Neustart alle τ Runden; Neustart nach Erkennung eines Wechsels (CUSUM auf der gewählten Station, eigene Übertragung, wahlweise 2 % Zwangserkundung);
  Orakel-Neustart (kennt die Sprungzeiten, nur bei Sprüngen). **Alle drei Neustartverfahren laufen mit Thompson Sampling (Beta(1,1))**; andere Basisverfahren sind nicht gemessen. Dazu die Kontrolle SW-UCB ohne Vergessen (τ = ∞). Die Gedächtnislänge τ ist bei Abzinsung der Zerfall 1 − 1/τ.
* **Maßstab:** der **dynamische Regret** Σ (beste Rate der Runde − Rate der gewählten Station). Daneben der **statische** Regret gegen die beste feste Station; er ist nie größer und kann negativ sein.
* Die Formeln stehen im Expander **📐 Mathematische Formulierung** der App.

## Methodik

* **Zufall:** zählerbasierte, vektorisierte SplitMix64-Ströme (`bwa_rng.py`); Beta- und Normalwerte über die inverse Verteilungsfunktion (SciPy). Alle Verfahren sehen dieselbe Welt und dieselben Münzwürfe. Die ersten *n* Läufe hängen nicht davon ab, wie viele Läufe gerechnet werden.
* **Zwei Rechenwege:** Abschnitt 1 der App rechnet live (5 bis 30 Läufe, 1000 bis 10 000 Runden). Abschnitte 2 bis 4 benutzen die **vorgerechnete Tabelle** `bwa_tabellen.json` (100 Läufe, 10 000 Runden, Zufalls-Seed 2026), erzeugt mit `python tools/bwa_tabellen.py`.
* **Rechenzeit:** Der teuerste Fall der Seitenleiste (30 Läufe, 10 000 Runden, sechs Verfahren) braucht im Test weniger als zwei Minuten Rechenzeit (CPU-Zeit; unter Parallellast kann die Wartezeit länger sein).
* **Gleichstände:** gleiche Indizes entscheidet die kleinste Stationsnummer.
* **Vergleiche:** „klar besser“ heißt mehr als drei Standardfehler der gepaarten Differenz (gleiche Welten). Das ist eine feste Regel dieser Demo, kein Test mit Korrektur für viele Vergleiche.
* **Literatur** (nur als gelesene Sätze, Beweise nicht durchgearbeitet): Garivier und Moulines (arXiv 0805.3415, erste Fassung): D-UCB, SW-UCB, Bemerkung 9 (τ = 2*B*√(*T* ln *T*/Υ), braucht *T* und die Wechselzahl Υ), Satz 13 mit Bemerkung 16. Lattimore und Szepesvári, Satz 31.2 mit Anmerkung 2 und Gleichung 31.4 (Neustart bei **bekannten** Wechselzeiten). Thompson-Fenster, CUSUM-Neustart und Orakel-Neustart sind eigene Umsetzungen (nicht als Neuheit gemeint). Abgezinstes Thompson Sampling beschreiben Raj und Kalyani (arXiv 1707.09727v1, Algorithmus 1, „dTS“); D-Thompson rechnet hier so, mit den Startwerten α₀ = β₀ = 1. Liu, Lee und Shroff (arXiv 1711.03539v2, „CUSUM-UCB“) verbinden ebenfalls einen zweiseitigen CUSUM-Detektor je Station mit einem Neustart, aber mit UCB statt Thompson, mit dem Mittel der ersten *M* Beobachtungen als Bezugswert und mit Neustart nur der Station, die Alarm gibt (hier: laufendes Mittel, Neustart aller Stationen); mit CUSUM-UCB wird hier nicht verglichen.

## Befunde (gemessen, keine Behauptungen)

Messbasis, wenn nichts anderes steht: die vorgerechnete Tabelle (100 Läufe, 10 000 Runden, Zufalls-Seed 2026), Mittel des dynamischen Regrets. Alle Zahlen stehen in `tests/test_claims.py` (die τ-Werte nach Bemerkung 9 in `tests/test_algorithm.py`). Parameter wie τ sind, wo „bestes“ steht, **nachträglich auf denselben Läufen gewählt** (optimistisch).

### Wer gewinnt wann

| Szenario | Thompson | UCB1 | Kontrolle τ = ∞ | bestes Fenster / Abzinsung | CUSUM (h = 8, δ = 0,1) | Orakel-Neustart |
|---|---|---|---|---|---|---|
| keine Sprünge | **38** | 213 | 74 | 63 | 49 | 38 |
| 1 Sprung | 449 | 285 | 191 | 206 | **89** | 62 |
| 3 Sprünge | 819 | 381 | 339 | 347 | **159** | 111 |
| 10 Sprünge | 1236 | 545 | 600 | 574 | **365** | 231 |
| 30 Sprünge | 1582 | **717** | 802 | 762 | 767 | 481 |
| 100 Sprünge | 1826 | 1015 | 1131 | **986** | 1393 | 927 |
| Drift σ = 0,001 | 61 | 211 | 83 | 76 | 73 | – |
| Drift σ = 0,003 | 374 | 279 | 250 | 201 | 184 | – |
| Drift σ = 0,01 | 1197 | 579 | 667 | 488 | **458** | – |
| Drift σ = 0,03 | 2210 | 983 | 1180 | **907** | 1015 | – |
| Nachbau (*K* = 3) | 758 | 602 | 633 | **237** | 370 | 63 |
| verdeckter Sprung | 757 | 201 | 245 | **147** | 677 | 46 |
| sichtbarer Sprung | 533 | 281 | 157 | 194 | **87** | 66 |

**Fett:** das kleinste der ersten fünf Spalten, wenn es mehr als drei Standardfehler vor jeder anderen dieser Spalten liegt; der Orakel-Neustart ist Referenz und zählt nicht. „Bestes Fenster / Abzinsung“ sind SW-/D-UCB und SW-/D-Thompson mit dem besten τ; der Neustart alle τ Runden steht nicht in der Tabelle. Bei 100 Sprüngen ist D-UCB mit τ = 5000 (986) von D-UCB ohne Vergessen (995), das keine eigene Spalte hat, nicht klar getrennt. Tabelle und Fettdruck gelten für den Zufalls-Seed 2026; bei Drift σ = 0,001, 0,003 und 0,03 ist die Reihenfolge von CUSUM und den Verfahren ohne Vergessen knapp (siehe unten).

### Einzelbefunde

| Frage | Befund | Test |
|---|---|---|
| Kostet Vergessen etwas, wenn sich nichts ändert? | Ja. Thompson 38, UCB1 213 (5,7-fach), bestes Fenster 63. Der CUSUM-Neustart kostet mit h = 8 49 (31 % mehr als Thompson), mit h = 16 38, mit h = 4 371 (Fehlalarme). | `test_ohne_wandel_ist_thompson_vorn` |
| Wie teuer ist stationäres Thompson bei Sprüngen? | Gegen das beste Verfahren mit Vergessen oder Neustart das 5,03-, 5,16-, 3,39-, 2,09- und 1,85-Fache bei 1, 3, 10, 30 und 100 Sprüngen. UCB1 ist weniger anfällig: 3,19-, 2,40-, 1,49- und 0,95-fach bei 1, 3, 10 und 30. | `test_thompson_kostet_ab_drei_spruengen_mindestens_das_doppelte_des_besten`, `test_ucb1_gegen_das_beste_verfahren_mit_vergessen` |
| Ist Thompson immer das schlechteste abgestimmte Verfahren? | Nein. Verglichen mit den fünf τ-Familien beim besten τ, UCB1 und CUSUM (h = 8) ist es das bei 3 bis 100 Sprüngen, Drift 0,01 und 0,03, im Nachbau und in beiden Versuchen; nicht bei 1 Sprung, Drift 0,001 und 0,003 und nicht ohne Wandel. | `test_wann_ist_thompson_das_schlechteste_der_abgestimmten_verfahren` |
| Gewinnt der Neustart nach Erkennung? | Mit h = 8 und δ = 0,1 bei seltenen Sprüngen (1, 3, 10): 89, 159, 365 gegen 191, 339, 545 beim besten Verfahren ohne Vergessen (8,1, 11,3 und 17,4 Standardfehler) und gegen 206, 347, 574 beim besten Fenster (13,9, 25,3, 22,4). Bei 30 Sprüngen liegt UCB1 vorn (717 gegen 767, 4,2 Standardfehler; h = 4: 757), bei 100 deutlich (CUSUM 1393, mit h = 4 1231, D-UCB ohne Vergessen 995). | `test_cusum_gewinnt_bei_seltenen_spruengen`, `test_cusum_verliert_bei_haeufigen_spruengen` |
| Und mit anderer Schwelle h (δ = 0,1)? | Sie zählt ebenso wie δ. h = 4 kostet bei 1 und 3 Sprüngen 390 und 425 und liegt klar hinter dem besten Verfahren ohne Vergessen (191, 339) und hinter UCB1 (285, 381). h = 32 kostet bei 10 Sprüngen 676 gegen 545. h = 8 und h = 16 liegen bei 1, 3 und 10 Sprüngen klar vorn. | `test_die_schwelle_h_entscheidet_ebenso` |
| Und bei Drift? | Nur bei σ = 0,01 ist das Bild stabil: CUSUM liegt auf allen fünf gerechneten Zufalls-Seeds klar vor dem besten Verfahren ohne Vergessen (Tabelle: 6,7 Standardfehler). Bei σ = 0,001, 0,003 und 0,03 ist es knapp und hängt am Seed: Bei 0,001 ist Thompson auf manchen Seeds klar besser, bei 0,003 CUSUM, bei 0,03 D-UCB ohne Vergessen; auf anderen Seeds ist jeweils kein klarer Unterschied. | `test_cusum_bei_drift`, `test_drift_nur_bei_001_auf_fuenf_seeds_stabil` |
| Wie empfindlich ist h? | h = 8 liegt außer im verdeckten Fall höchstens das 1,40-Fache über dem besten h aus {4, 8, 16, 32}; im verdeckten Fall das 3,1-Fache. h = 4 kostet ohne Wandel das 9,9-Fache des besten h (Fehlalarme). | `test_h_acht_gegen_den_besten_detektor` |
| Wie lang soll das Gedächtnis sein? | Das beste τ der Thompson-Fenster (Gleitfenster und Abzinsung) fällt mit der Zahl der Sprünge: 5000, 1214, 800, 400, 250, 120 bei 0, 1, 3, 10, 30, 100. Neustart alle τ Runden: 5000, 2500, 1214, 800, 400, 250. Bei D-UCB liegt das beste τ in allen Sprung-Szenarien am oberen Rand (5000): kein inneres Optimum gemessen. | `test_bestes_tau_der_thompson_fenster_faellt_mit_der_sprunghaeufigkeit` |
| Gibt es ein τ für alles? | **Keines verlässlich.** Regel dieser Demo: höchstens 1,5-fach des besten τ in mindestens 8 von 9 nichtstationären Szenarien **und** ohne Wandel höchstens 3-fach Thompson. Auf dem Seed der Tabelle erfüllt nur D-Thompson mit τ = 2500 beides, knapp (8 von 9, bei Drift 0,03 1,72-fach; ohne Wandel 2,69-fach). Auf vier weiteren Seeds (777, 1, 31337, 12345) fällt es jedes Mal durch (höchstens 7 von 9). SW-UCB und D-UCB erfüllen die zweite Bedingung auf allen fünf Seeds bei keinem τ (mindestens 3-fach Thompson); die erste erfüllen sie auf dem Seed der Tabelle (SW-UCB τ = 2500: 8 von 9, 5000: 9 von 9; D-UCB 2500: 9 von 9). | `test_welches_tau_die_regel_erfuellt`, `test_auf_anderen_seeds_faellt_d_thompson_2500_durch`, `test_ucb_fenster_erfuellen_die_zweite_bedingung_auf_keinem_seed` |
| Was kostet ein falsches τ? | SW-Thompson mit τ = 400 bis zum 4,15-Fachen des besten τ, mit τ = 30 bis zum 15,9-Fachen (nichtstationäre Szenarien). | `test_ein_festes_kleines_tau_ist_weit_vom_besten_entfernt` |
| Ist es das Vergessen, das SW-UCB hilft? | Nur teilweise. SW-/D-UCB mit dem besten τ liegen bei 1 bis 30 Sprüngen **nicht** unter der besten UCB-Kontrolle ohne Vergessen (UCB1 oder τ = ∞), erst bei Drift 0,01 und 0,03 deutlich. SW-UCB hat mit ξ = 0,6 eine schmalere Weite als UCB1: ohne Vergessen liegt sie bei 0 bis 3 Sprüngen und Drift bis 0,003 vor UCB1 (dort stammt ein Teil eines Vorsprungs aus der Weite), bei 10 bis 100 Sprüngen und Drift ab 0,01 dagegen dahinter. | `test_ucb_fenster_gegen_die_stationaeren_ucb_kontrollen`, `test_die_schmale_weite_hilft_nur_bei_seltenem_wandel` |
| Hilft die Theorie zur Fensterlänge? | Mit τ nach Bemerkung 9 (607, 350, 192, 111, 61 bei Υ = 1, 3, 10, 30, 100) kostet SW-UCB 574, 773, 1018, 1235, 1459 und damit in allen fünf Fällen mehr als UCB1 (285, 381, 545, 717, 1015). Die Aussage der Literatur ist asymptotisch, das ist kein Widerspruch. | `test_bemerkung_9_ist_in_diesem_vehikel_schlechter_als_ucb1` |
| Was bedeutet ein negativer statischer Regret? | Bei 10 Sprüngen hat Thompson einen statischen Regret von −183, verschenkt aber dynamisch 1236. | `test_statischer_regret_ist_negativ_obwohl_dynamisch_viel_liegen_bleibt` |

### Die δ-Zeile: die Abstimmung wandert von τ zu δ (und h)

CUSUM-Neustart mit h = 8, Toleranz δ variiert; die Lücke zwischen bester und zweitbester Station ist 0,2.

| Sprünge | δ = 0,03 | 0,05 | 0,1 | 0,2 | 0,3 |
|---|---|---|---|---|---|
| 1 | 346 | 197 | 89 | 110 | 267 |
| 3 | 381 | 242 | 159 | 294 | 623 |
| 10 | 488 | 401 | 365 | 625 | 1118 |
| 30 | 758 | 713 | 767 | 1126 | 1537 |
| 100 | 1274 | 1295 | 1393 | 1730 | 1825 |

Nur δ = 0,1 (die halbe Lücke) liegt bei 1, 3 **und** 10 Sprüngen klar vor dem besten Verfahren ohne Vergessen. An den Rändern hängt es vom Szenario ab: δ = 0,2 gewinnt noch bei 1 Sprung, ist aber bei 10 Sprüngen klar schlechter als UCB1; δ = 0,03 gewinnt nur bei 10 Sprüngen; bei 30 und 100 gewinnt keines. (`test_delta_tabelle`, `test_delta_gegen_das_beste_stationaere_verfahren`)

### Sichtbarer oder verdeckter Wandel

| Verfahren | sichtbarer Sprung | verdeckter Sprung | Nachbau (*K* = 3) |
|---|---|---|---|
| Thompson | 533 | 757 | 758 |
| UCB1 | 281 | 201 | 602 |
| SW-Thompson, τ = 1214 | 253 | 174 | 257 |
| SW-UCB, τ = 1214 | 386 | 346 | 293 |
| CUSUM (h = 8, δ = 0,1) | 87 | 677 | 370 |
| CUSUM mit 2 % Zwangserkundung | 123 | 607 | 346 |
| Orakel-Neustart | 66 | 46 | 63 |

* Derselbe Detektor, der beim sichtbaren Sprung vorn liegt, fällt beim verdeckten weit zurück (12,6 Standardfehler hinter SW-Thompson). Er prüft nur die gewählte Station. Er schlägt je Lauf 1,34-mal (sichtbar) bzw. 0,66-mal (verdeckt) an; der Median des Regrets ist 83 bzw. 680, und 59 von 100 verdeckten Läufen (sichtbar: keiner) liegen über 500.
* Empfindlicher eingestellt (h = 4 bzw. δ = 0,03) kostet er im verdeckten Fall nur 221 bzw. 219. Der Preis: beim sichtbaren Sprung 391 bzw. 351 statt 87, ohne Wandel mit h = 4 371 statt 49. Vermutlich bringen die häufigeren Neustarts die anderen Stationen wieder ins Spiel; das ist nicht isoliert gemessen.
* Im Nachbau liegt SW-Thompson mit τ = 800 (237) vorn. Der Neustart alle 2500 Runden ist dort kein Befund: Sein Neustart bei Runde 5000 fällt zufällig mit dem zweiten Wechsel zusammen, und ohne diesen Zufall verliert er seinen Vorsprung. D-UCB mit τ = 400 (entspricht γ = 1 − 1/(4√*T*)) liegt mit 631 nicht unter UCB1, mit τ = 1214 schon (461).

(`test_tabelle_sichtbar_verdeckt_nachbau`, `test_der_detektor_sieht_den_verdeckten_sprung_schlechter`, `test_nachbau_fenster`, `test_neustart_alle_2500_gewinnt_den_nachbau_nur_durch_den_zeitpunkt`)

## Ehrliche Grenzen

* **Ein Vehikel:** 5 Stationen (Nachbau: 3), Lücke 0,2 nach jedem Sprung, *T* = 10 000; bei einem Sprung werden alle Raten neu gezogen und die alte beste Station fällt immer (außer in Nachbau und verdecktem Sprung). Für andere Größen ist nichts gemessen.
* **Beste Parameter nachträglich** je Szenario auf denselben Läufen gewählt; das begünstigt die Familien mit vielen Werten.
* **τ-Gitter** von 30 bis 5000; bei D-UCB in allen Sprung-Szenarien und ohne Wandel bei allen fünf Familien liegt das Beste am oberen Rand.
* **h** nur aus {4, 8, 16, 32}; **δ** nur mit h = 8 variiert; die gemeinsame Wahl ist nicht vermessen. Die Zwangserkundung ist nur mit 2 % gemessen. Die Neustartverfahren sind nur mit Thompson Sampling gemessen.
* **Die τ-Regel ist eine Setzung**, und ihr Ergebnis hängt am Zufalls-Seed (siehe oben). Die Aussage „es gibt ein robustes τ“ wird deshalb nicht gemacht.
* **Die Tabelle beruht auf einem Zufalls-Seed.** Über mehrere Seeds gegengerechnet sind nur die τ-Regel (D-Thompson τ = 2500 und die zweite Bedingung der UCB-Familien) und die Drift-Vergleiche von CUSUM.
* **Drift nur als Irrfahrt:** kein periodischer, kontextabhängiger oder gegen den Spieler gerichteter Wandel; kein EXP3.S.
* **Sichtbar gegen verdeckt** unterscheiden sich auch in der Höhe des neuen besten Werts (verdeckt höher); der Versuch trennt Sichtbarkeit nicht sauber von der Sprunggröße. Die Erklärung „der Detektor sieht den Sprung nicht“ ist deshalb eine begründete Deutung, kein Beweis.
* **Nachbau nach dem Text** der Quelle; mit der Abbildung dort ist er nicht verglichen.
* **Eigene Umsetzungen** (Thompson-Fenster, CUSUM, Orakel-Neustart): Für sie belegt die Demo keine Garantie. Der Orakel-Neustart ist keine untere Schranke.

## Verifikation

Die Suite hat 273 Tests (`pytest --collect-only -q tests`), alle bestanden auf Windows mit Python 3.14 und in der Linux-CI mit Python 3.12.

* **Handrechnung** (`tests/test_algorithm.py`): SW-UCB-Indizes 1,0741 und 0,8119, die beiden Regrets an vier Runden, τ nach Bemerkung 9, SplitMix64.
* **Orakel** (`tests/test_oracle_wandel.py`): eine einfache skalare Fassung aller Verfahren wählt auf denselben Zufallsströmen Zug für Zug dieselben Stationen wie die vektorisierte.
* **Eigenschaften** (`tests/test_eigenschaften.py`): dynamischer Regret nie negativ, statischer nie größer als dynamischer, verschachtelte Sprungzeiten, Fenster ≥ *T* gleich Kontrolle, Orakel-Neustart ohne Sprünge gleich Thompson.
* **Zahlen der README und der App** (`tests/test_claims.py`): Stichproben beider Tabellen werden neu gerechnet, alle Aussagen aus ihnen abgeleitet.
* **Oberfläche:** AppTest (jeder Button, jeder Regler an Minimum und Maximum, jedes Szenario, jedes Verfahren, leere Auswahl, teuerster Fall; außer beim teuersten Fall und der Standardseite mit auf 500 Runden verkürzter Welt), Verdikte, Presets, Layout, Footer, Laufzeit-Importe, Randfälle.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.gitignore` | venv, Caches, Streamlit-Secrets |
| `.streamlit/config.toml` | Streamlit-Einstellungen (keine Nutzungsstatistik) |
| `app.py` | Streamlit-App |
| `bwa_constants.py` | Regler-Grenzen, feste Annahmen, Szenarien, Verfahren, Presets |
| `bwa_rng.py` | Zufallsquelle SplitMix64 (vektorisiert) |
| `bwa_welt.py` | Welten: Sprünge, Drift, Nachbau, verdeckter und sichtbarer Sprung |
| `bwa_verfahren.py` | Die Verfahren, Regret, Neustarts |
| `bwa_lauf.py` | Einstellungen, Standardfehler, Vergleiche, Zahlenformat |
| `bwa_karte.py` | Auswertung der vorgerechneten Tabelle |
| `bwa_urteile.py` | Verdikttexte |
| `bwa_darstellung.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `bwa_layout.py` | Fester Kopf (Stylesheet) |
| `bwa_presets.py` | Permalink (Begrenzen), Presets, Zufalls-Seed-Button |
| `bwa_tabellen.json` | Vorgerechnete Tabelle |
| `bwa_gegenprobe.json` | Gegenrechnung auf vier weiteren Seeds (nur die Zellen, von denen eine Aussage abhängt) |
| `tools/bwa_tabellen.py` | Erzeugt beide Tabellen neu |
| `requirements-dev.txt` | Laufzeit plus pytest |
| `requirements.txt` | Laufzeit-Bibliotheken (ungepinnt) |
| `tests/` | Handrechnung, Orakel, Eigenschaften, Randfälle, Verdikte, Zahlen der README, Presets, Layout, AppTest-Rauchtest, Footer, Laufzeit-Importe |

## Bewusst nicht umgesetzt

* **Adaptive Wahl von τ, h oder δ** (etwa mehrere Fensterlängen parallel): ein eigenes Thema.
* **EXP3.S und andere Verfahren gegen gegnerische Folgen mit Wechseln:** in der Reihe nicht behandelt. Das Stück [Gegner statt Zufall](https://sebastianhanisch-bandit-gegner-demo.streamlit.app/) betrachtet nur vorab festgelegte Folgen mit EXP3.
* **Der beste Arm hängt von Merkmalen ab:** ein anderes Problem, siehe [Kontextuelle Bandits](https://sebastianhanisch-kontext-bandit-demo.streamlit.app/).
* **PDF-Export:** nicht vorhanden.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

Die Tabellen neu erzeugen (mehrere Minuten, parallel): `python tools/bwa_tabellen.py`.

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly, NumPy und SciPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
