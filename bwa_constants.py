"""Konstanten: Regler-Grenzen, feste Annahmen, Szenarien, Verfahren, Farben und Presets."""

# Vehikel (wie in der Bandit-Demo: K Ladestationen mit Erfolgswahrscheinlichkeit, hier veränderlich)
K = 5                       # Stationen (Nachbau nach Garivier und Moulines: K = 3)
BASIS = 0.5                 # die übrigen Stationen streuen um diesen Wert ...
STREUUNG = 0.05             # ... mit dieser Standardabweichung
ABSTAND = 0.2               # die beste Station liegt genau so weit über der zweitbesten (nach jedem Sprung neu)
KLEMME_LO, KLEMME_HI = 0.02, 0.98
DRIFT_LO, DRIFT_HI = 0.05, 0.95   # Irrfahrt: an diesen Rändern reflektiert

XI = 0.6                    # Weite von SW-UCB und D-UCB (ξ > 1/2 nach Garivier und Moulines), B = 1
CUSUM_NMIN = 20             # der Detektor urteilt erst, wenn die gewählte Station seit dem letzten Neustart so oft gezogen wurde
D_UCB_NULL = 1e-9           # abgezinste Zählung unter diesem Wert: Station gilt als unbesucht (Index unendlich)

# Gedächtnislänge (Fenster, Zerfall 1 - 1/τ, Neustartperiode)
TAUS = (30, 60, 120, 250, 400, 800, 1214, 2500, 5000)
DEFAULT_TAU = 1214
H_WERTE = (4, 8, 16, 32)
DEFAULT_H = 8
DELTA_WERTE = (0.03, 0.05, 0.1, 0.2, 0.3)
DEFAULT_DELTA = 0.1
ERKUNDUNG = 0.02            # Anteil gleichverteilter Zwangserkundung beim CUSUM-Neustart (wahlweise)

RUNS_MIN, RUNS_MAX, DEFAULT_RUNS = 5, 30, 10
T_MIN, T_MAX, T_SCHRITT, DEFAULT_T = 1000, 10000, 500, 10000
SEED_MAX, DEFAULT_SEED = 999999, 2026
MAX_VERFAHREN = 6

# Die Vorrechnung (tools/bwa_tabellen.py)
TABELLE_T = 10000
TABELLE_LAEUFE = 100
TABELLE_SEED = 2026
TABELLE_DATEI = "bwa_tabellen.json"
GEGEN_DATEI = "bwa_gegenprobe.json"      # die Zellen der Gegenrechnung auf GEGEN_SEEDS
GEGEN_SEEDS = (777, 1, 31337, 12345)   # weitere Zufalls-Seeds, mit denen die Aussagen zur τ-Regel und zur Drift gegengerechnet sind (tests/test_claims.py)

# Szenarien: Schlüssel (in Tabelle und Rechnung), Anzeigename; im Permalink als Index
SZENARIEN = (
    "sprung_0", "sprung_1", "sprung_3", "sprung_10", "sprung_30", "sprung_100",
    "drift_0.001", "drift_0.003", "drift_0.01", "drift_0.03",
    "nachbau", "verdeckt", "sichtbar",
)
SZENARIO_NAMEN = {
    "sprung_0": "Keine Sprünge (Raten fest)",
    "sprung_1": "1 Sprung der besten Station",
    "sprung_3": "3 Sprünge",
    "sprung_10": "10 Sprünge",
    "sprung_30": "30 Sprünge",
    "sprung_100": "100 Sprünge",
    "drift_0.001": "Drift (Irrfahrt σ = 0,001 je Runde)",
    "drift_0.003": "Drift σ = 0,003",
    "drift_0.01": "Drift σ = 0,01",
    "drift_0.03": "Drift σ = 0,03",
    "nachbau": "Nachbau nach Garivier und Moulines (K = 3)",
    "verdeckt": "Ein verdeckter Sprung (beste alte Station bleibt)",
    "sichtbar": "Ein sichtbarer Sprung (beste alte Station fällt)",
}
DEFAULT_SZENARIO = SZENARIEN.index("sprung_3")
# Szenarien, über die die Robustheits-Regel für τ urteilt (nichtstationär, ohne die Sonderfälle)
ROBUSTHEIT_SZENARIEN = ("sprung_1", "sprung_3", "sprung_10", "sprung_30", "sprung_100", "drift_0.001", "drift_0.003", "drift_0.01", "drift_0.03")

# Verfahren der Auswahlliste (im Permalink als Index)
VERFAHREN = ("ts", "ucb1", "sw_ucb", "d_ucb", "sw_ts", "d_ts", "rs_per", "rs_cusum", "rs_orakel", "sw_ucb_inf")
VERFAHREN_NAMEN = {
    "ts": "Thompson (stationär)",
    "ucb1": "UCB1 (stationär)",
    "sw_ucb": "SW-UCB (Gleitfenster)",
    "d_ucb": "D-UCB (Abzinsung)",
    "sw_ts": "SW-Thompson (Gleitfenster)",
    "d_ts": "D-Thompson (Abzinsung)",
    "rs_per": "Neustart alle τ Runden",
    "rs_cusum": "Neustart nach Erkennung (CUSUM)",
    "rs_orakel": "Orakel-Neustart (kennt die Sprünge)",
    "sw_ucb_inf": "Kontrolle: SW-UCB ohne Vergessen (τ = ∞)",
}
TAU_VERFAHREN = ("sw_ucb", "d_ucb", "sw_ts", "d_ts", "rs_per")   # hängen an der Gedächtnislänge τ
DEFAULT_VERFAHREN = ("ts", "ucb1", "sw_ucb", "sw_ts", "rs_cusum")

FARBEN = {
    "ts": "#c0392b", "ucb1": "#2c3e50", "sw_ucb": "#1f77b4", "d_ucb": "#17a2b8", "sw_ts": "#e67e22", "d_ts": "#c9a227",
    "rs_per": "#8e44ad", "rs_cusum": "#2F6B65", "rs_orakel": "#8a8a8a", "sw_ucb_inf": "#7f8fa6",
}
STATION_FARBEN = ("#1f77b4", "#e67e22", "#2ca02c", "#d62728", "#9467bd")

SIGNIFIKANT_SE = 3.0        # „klar besser“: Abstand der gepaarten Differenz größer als so viele Standardfehler
ROBUST_FAKTOR = 1.5         # τ0 gilt in einem Szenario als „gut genug“, wenn es höchstens das 1,5-fache des besten τ kostet
ROBUST_MINDESTENS = 8       # ... in mindestens 8 der 9 nichtstationären Szenarien ...
ROBUST_STATIONAER = 3.0     # ... und ohne Wandel höchstens das 3-fache von stationärem Thompson

_STD = {"szenario": DEFAULT_SZENARIO, "verfahren": DEFAULT_VERFAHREN, "tau": DEFAULT_TAU, "h": DEFAULT_H,
        "delta": DEFAULT_DELTA, "erkunden": False, "runs": DEFAULT_RUNS, "t": DEFAULT_T, "seed": DEFAULT_SEED}


def _preset(szenario, **kw):
    p = dict(_STD)
    p["szenario"] = SZENARIEN.index(szenario)
    p.update(kw)
    return p


PRESETS = {
    "Seltene Sprünge": _preset("sprung_3"),
    "Keine Sprünge": _preset("sprung_0"),
    "Häufige Sprünge": _preset("sprung_100", tau=400),
    "Schleichende Drift": _preset("drift_0.01", tau=400),
    "Verdeckter Sprung": _preset("verdeckt"),
}
PRESET_HELP = {
    "Seltene Sprünge": "Die beste Station wechselt dreimal in 10 000 Runden. Hier liegt der Neustart nach Erkennung (h = 8, δ = 0,1) weit vorn.",
    "Keine Sprünge": "Die Raten bleiben fest: Stationäres Thompson liegt vorn und Vergessen kostet. Gleichauf kommt nur ein Detektor, der fast nie anschlägt.",
    "Häufige Sprünge": "100 Sprünge in 10 000 Runden: Der Detektor meldet nur einen Teil davon, UCB1 liegt vor dem Neustart.",
    "Schleichende Drift": "Alle Raten laufen als Irrfahrt. Es gibt keine einzelnen Sprünge, die man erkennen könnte.",
    "Verdeckter Sprung": "Eine andere Station wird besser, die alte beste bleibt wie sie war: Wer nur die alte spielt, sieht nichts.",
}
