"""Jede Zahl aus README und App-Text, nachgerechnet über dieselben Funktionen wie die App.

Die vorgerechnete Tabelle bwa_tabellen.json (100 Läufe, T = 10 000, Zufalls-Seed 2026) und die Gegenrechnung bwa_gegenprobe.json (weitere Seeds) entstehen mit tools/bwa_tabellen.py. Stichproben werden hier neu
gerechnet und mit den Tabellen verglichen (weil die ersten k Läufe nicht von der Zahl der Läufe abhängen, reicht dafür meist ein Präfix, Lauf für Lauf verglichen); die übrigen Tests lesen die Tabellen. Gleitkomma-Werte nur mit Toleranz, weil Beta-Werte zwischen SciPy-Versionen in der letzten Stelle abweichen können."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

import bwa_constants as C
import bwa_karte as K
import bwa_lauf as L
import bwa_verfahren as V
import bwa_welt as W

CUS = "rs_cusum:h8:d0.1:e0"
STATIONAER = ["ts", "ucb1", "sw_ucb:inf", "d_ucb:inf"]
UCB_STATIONAER = ["ucb1", "sw_ucb:inf", "d_ucb:inf"]


def m(s, k):
    return K.mittel(s, k)


def rund(s, k):
    return int(round(m(s, k)))


def in_se(s, a, b):
    """Gepaarte Differenz a - b in Standardfehlern (positiv: b ist besser)."""
    return K.vergleich(s, a, b)[1]


# ---------------------------------------------------------------- Die Tabelle selbst

def test_tabelle_passt_zu_konstanten_und_ist_vollstaendig():
    meta = K.lade()["meta"]
    assert (meta["T"], meta["laeufe"], meta["seed"]) == (C.TABELLE_T, C.TABELLE_LAEUFE, C.TABELLE_SEED) == (10000, 100, 2026)
    for s in C.SZENARIEN:
        zellen = K.lade()["szenarien"][s]
        assert list(zellen) == K.schluessel_der_tabelle(s)
        assert all(len(z["dyn"]) == 100 for z in zellen.values())


# eine Stichprobe über alle Verfahrensarten, Welten und Zufallsströme: drei Zellen ganz (mit statischem Regret und Neustarts), der Rest als Präfix von PRAEFIX Läufen
GANZ = [("sprung_10", "ucb1"), ("sprung_10", CUS), ("sprung_3", "rs_orakel")]
PRAEFIX = 10
STICHPROBE = [
    ("sprung_10", "ts"), ("sprung_3", "sw_ts:800"), ("sprung_30", "d_ucb:5000"), ("sprung_100", "rs_per:250"), ("drift_0.01", "d_ts:400"), ("verdeckt", "rs_cusum:h8:d0.1:e0.02"),
    ("sichtbar", "sw_ucb:inf"), ("nachbau", "rs_per:2500"),
]


@pytest.mark.parametrize("s,k", GANZ, ids=[f"{s}-{k}" for s, k in GANZ])
def test_stichprobe_der_tabelle_ganze_zelle(s, k):
    welt = W.baue_welt(s, C.TABELLE_T, C.TABELLE_LAEUFE, C.TABELLE_SEED)
    e = V.simuliere(K.verfahren_zu(k, s), welt, C.TABELLE_SEED)
    assert np.allclose(e.dyn, K.dyn(s, k), rtol=2e-3, atol=2.0)
    assert e.dyn.mean() == pytest.approx(m(s, k), rel=2e-3, abs=1.0)
    assert e.fest.mean() == pytest.approx(K.fest(s, k), rel=2e-3, abs=1.0)
    assert e.neustarts.mean() == pytest.approx(K.neustarts(s, k), abs=0.05)


@pytest.mark.parametrize("s,k", STICHPROBE, ids=[f"{s}-{k}" for s, k in STICHPROBE])
def test_stichprobe_der_tabelle_praefix(s, k):
    welt = W.baue_welt(s, C.TABELLE_T, PRAEFIX, C.TABELLE_SEED)
    e = V.simuliere(K.verfahren_zu(k, s), welt, C.TABELLE_SEED)
    assert np.allclose(e.dyn, K.dyn(s, k)[:PRAEFIX], rtol=2e-3, atol=2.0)


def test_die_ersten_laeufe_der_app_sind_die_ersten_laeufe_der_tabelle():
    welt = W.baue_welt("sprung_3", 10000, 8, C.TABELLE_SEED)
    e = V.simuliere(K.verfahren_zu("sw_ts:1214", "sprung_3"), welt, C.TABELLE_SEED)
    assert np.allclose(e.dyn, K.dyn("sprung_3", "sw_ts:1214")[:8], rtol=2e-3, atol=2.0)


# ---------------------------------------------------------------- README: Haupttabelle

# Szenario: Thompson, UCB1, Kontrolle τ = ∞, bestes Fenster/Abzinsung, CUSUM h = 8, Orakel
HAUPT = {
    "sprung_0": (38, 213, 74, 63, 49, 38),
    "sprung_1": (449, 285, 191, 206, 89, 62),
    "sprung_3": (819, 381, 339, 347, 159, 111),
    "sprung_10": (1236, 545, 600, 574, 365, 231),
    "sprung_30": (1582, 717, 802, 762, 767, 481),
    "sprung_100": (1826, 1015, 1131, 986, 1393, 927),
    "drift_0.001": (61, 211, 83, 76, 73, None),
    "drift_0.003": (374, 279, 250, 201, 184, None),
    "drift_0.01": (1197, 579, 667, 488, 458, None),
    "drift_0.03": (2210, 983, 1180, 907, 1015, None),
    "nachbau": (758, 602, 633, 237, 370, 63),
    "verdeckt": (757, 201, 245, 147, 677, 46),
    "sichtbar": (533, 281, 157, 194, 87, 66),
}


@pytest.mark.parametrize("s", list(HAUPT))
def test_haupttabelle(s):
    ts, ucb1, kontrolle, fenster, cus, orakel = HAUPT[s]
    assert rund(s, "ts") == ts and rund(s, "ucb1") == ucb1 and rund(s, "sw_ucb:inf") == kontrolle
    assert rund(s, K.bestes(s, K.fensterfamilien())) == fenster and rund(s, CUS) == cus
    if orakel is None:
        assert not K.ist_sprungwelt(s)
    else:
        assert rund(s, "rs_orakel") == orakel


def test_fettdruck_der_haupttabelle():
    """Fett: kleinster Wert der ersten fünf Spalten, mehr als drei Standardfehler vor jeder anderen dieser Spalten."""
    fett = {}
    for s in C.SZENARIEN:
        spalten = {"ts": "ts", "ucb1": "ucb1", "kontrolle": "sw_ucb:inf", "fenster": K.bestes(s, K.fensterfamilien()), "cusum": CUS}
        sieger = min(spalten, key=lambda n: m(s, spalten[n]))
        if all(in_se(s, k, spalten[sieger]) > 3 for n, k in spalten.items() if n != sieger):
            fett[s] = sieger
    assert fett == {"sprung_0": "ts", "sprung_1": "cusum", "sprung_3": "cusum", "sprung_10": "cusum", "sprung_30": "ucb1", "sprung_100": "fenster", "drift_0.01": "cusum",
                    "drift_0.03": "fenster", "nachbau": "fenster", "verdeckt": "fenster", "sichtbar": "cusum"}


def test_welten_wechsel_der_besten_station_und_abstand():
    w = K.lade()["welten"]
    assert [round(w[f"drift_{x}"]["wechsel_je_lauf"]) for x in ("0.001", "0.003", "0.01", "0.03")] == [9, 79, 308, 893]
    assert all(w[f"sprung_{u}"]["abstand_mittel"] == 0.2 for u in (0, 1, 3, 10, 30, 100))


# ---------------------------------------------------------------- Ohne Wandel, Wandel schadet den Stationären

def test_ohne_wandel_ist_thompson_vorn():
    assert min(m("sprung_0", k) for k in ["ts", "ucb1", "sw_ucb:inf", "d_ucb:inf", CUS] + K.fensterfamilien()) == m("sprung_0", "ts")
    assert m("sprung_0", CUS) / m("sprung_0", "ts") == pytest.approx(1.31, abs=0.015)      # 31 % mehr
    assert m("sprung_0", "ucb1") / m("sprung_0", "ts") == pytest.approx(5.7, abs=0.05)
    assert rund("sprung_0", "rs_cusum:h16:d0.1:e0") == 38 and rund("sprung_0", "rs_cusum:h4:d0.1:e0") == 371


def test_thompson_kostet_ab_drei_spruengen_mindestens_das_doppelte_des_besten():
    verhaeltnis = {u: m(f"sprung_{u}", "ts") / m(f"sprung_{u}", K.bestes(f"sprung_{u}", K.vergessende(f"sprung_{u}"))) for u in (1, 3, 10, 30, 100)}
    assert [round(verhaeltnis[u], 2) for u in (1, 3, 10, 30, 100)] == [5.03, 5.16, 3.39, 2.09, 1.85]


def test_ucb1_gegen_das_beste_verfahren_mit_vergessen():
    v = [m(f"sprung_{u}", "ucb1") / m(f"sprung_{u}", K.bestes(f"sprung_{u}", K.vergessende(f"sprung_{u}"))) for u in (1, 3, 10, 30)]
    assert [round(x, 2) for x in v] == [3.19, 2.40, 1.49, 0.95]


def test_statischer_regret_ist_negativ_obwohl_dynamisch_viel_liegen_bleibt():
    assert K.fest("sprung_10", "ts") == pytest.approx(-183, abs=1) and rund("sprung_10", "ts") == 1236


def test_wann_ist_thompson_das_schlechteste_der_abgestimmten_verfahren():
    """Vergleich: fünf Familien beim besten τ, UCB1, CUSUM (h = 8). Ja bei U = 3, 10, 30, 100, Drift 0,01 und 0,03, Nachbau und verdecktem Sprung; nein bei U = 1 und Drift 0,003."""
    schlechtestes = {}
    for s in C.SZENARIEN:
        andere = [m(s, f"{f}:{K.bestes_tau(s, f)[0]}") for f in K.FAMILIEN] + [m(s, "ucb1"), m(s, CUS)]
        schlechtestes[s] = m(s, "ts") >= max(andere)
    assert [s for s, b in schlechtestes.items() if b] == ["sprung_3", "sprung_10", "sprung_30", "sprung_100", "drift_0.01", "drift_0.03", "nachbau", "verdeckt", "sichtbar"]


# ---------------------------------------------------------------- Neustart nach Erkennung

def test_cusum_gewinnt_bei_seltenen_spruengen():
    for u, (cus, stat, k, se_stat, fen, se_fen) in {1: (89, 191, "sw_ucb:inf", 8.1, 206, 13.9), 3: (159, 339, "sw_ucb:inf", 11.3, 347, 25.3), 10: (365, 545, "ucb1", 17.4, 574, 22.4)}.items():
        s = f"sprung_{u}"
        assert K.bestes(s, STATIONAER) == k
        fenster = K.bestes(s, K.fensterfamilien())
        assert (rund(s, CUS), rund(s, k), rund(s, fenster)) == (cus, stat, fen)
        assert in_se(s, k, CUS) == pytest.approx(se_stat, abs=0.15) and in_se(s, fenster, CUS) == pytest.approx(se_fen, abs=0.15)


def test_cusum_verliert_bei_haeufigen_spruengen():
    assert rund("sprung_30", "ucb1") == 717 and rund("sprung_30", CUS) == 767 and in_se("sprung_30", "ucb1", CUS) == pytest.approx(-4.2, abs=0.15)
    assert rund("sprung_30", "rs_cusum:h4:d0.1:e0") == 757
    assert rund("sprung_100", CUS) == 1393 and rund("sprung_100", "rs_cusum:h4:d0.1:e0") == 1231 and rund("sprung_100", "d_ucb:inf") == 995
    assert rund("sprung_100", "d_ucb:5000") == 986 and abs(in_se("sprung_100", "d_ucb:inf", "d_ucb:5000")) < 3


def test_cusum_bei_drift():
    assert in_se("drift_0.003", "sw_ucb:inf", CUS) == pytest.approx(3.4, abs=0.15) and rund("drift_0.003", "sw_ucb:inf") == 250
    assert in_se("drift_0.01", "ucb1", CUS) == pytest.approx(6.7, abs=0.15)
    assert rund("drift_0.03", "d_ucb:inf") == 971 and in_se("drift_0.03", "d_ucb:inf", CUS) == pytest.approx(-3.4, abs=0.15)
    assert abs(in_se("drift_0.001", "ts", CUS)) < 3


def test_h_acht_gegen_den_besten_detektor():
    v = {s: m(s, CUS) / m(s, K.bester_detektor(s)) for s in C.SZENARIEN}
    ohne_verdeckt = [v[s] for s in C.SZENARIEN if s != "verdeckt"]
    assert max(ohne_verdeckt) == v["drift_0.001"] and round(max(ohne_verdeckt), 2) == 1.40
    assert round(v["verdeckt"], 1) == 3.1
    assert m("sprung_0", "rs_cusum:h4:d0.1:e0") / m("sprung_0", K.bester_detektor("sprung_0")) == pytest.approx(9.9, abs=0.06)


# Szenario: Regret je δ (0,03 / 0,05 / 0,1 / 0,2 / 0,3)
DELTA = {
    "sprung_1": (346, 197, 89, 110, 267),
    "sprung_3": (381, 242, 159, 294, 623),
    "sprung_10": (488, 401, 365, 625, 1118),
    "sprung_30": (758, 713, 767, 1126, 1537),
    "sprung_100": (1274, 1295, 1393, 1730, 1825),
}


@pytest.mark.parametrize("s", list(DELTA))
def test_delta_tabelle(s):
    assert tuple(int(round(v)) for _, v, _ in K.delta_sweep(s)) == DELTA[s]


def test_delta_gegen_das_beste_stationaere_verfahren():
    """„Gewinnt“ heißt: mehr als drei Standardfehler weniger dynamischer Regret als das beste Verfahren ohne Vergessen."""
    def gewinnt(s):
        st = K.bestes(s, STATIONAER)
        return [d for d in C.DELTA_WERTE if in_se(s, st, f"rs_cusum:h8:d{d}:e0") > 3]
    assert gewinnt("sprung_1") == [0.1, 0.2]
    assert gewinnt("sprung_3") == [0.05, 0.1]
    assert gewinnt("sprung_10") == [0.03, 0.05, 0.1]
    assert gewinnt("sprung_30") == [] and gewinnt("sprung_100") == []
    assert in_se("sprung_10", "ucb1", "rs_cusum:h8:d0.2:e0") < -3
    assert [d for d in C.DELTA_WERTE if all(d in gewinnt(f"sprung_{u}") for u in (1, 3, 10))] == [0.1]


def test_neustarts_bei_hundert_spruengen():
    """Der Detektor meldet nur einen Teil der Sprünge."""
    assert K.neustarts("sprung_100", CUS) == pytest.approx(22.5, abs=0.05)


# ---------------------------------------------------------------- Gedächtnislänge

def test_bestes_tau_der_thompson_fenster_faellt_mit_der_sprunghaeufigkeit():
    for fam in ("sw_ts", "d_ts"):
        assert [K.bestes_tau(f"sprung_{u}", fam)[0] for u in (0, 1, 3, 10, 30, 100)] == [5000, 1214, 800, 400, 250, 120]
    assert [K.bestes_tau(f"sprung_{u}", "d_ucb")[0] for u in (0, 1, 3, 10, 30, 100)] == [5000] * 6
    assert [K.bestes_tau("sprung_0", fam)[0] for fam in K.FAMILIEN] == [5000] * len(K.FAMILIEN) == [5000] * 5
    assert [K.bestes_tau(f"sprung_{u}", "rs_per")[0] for u in (0, 1, 3, 10, 30, 100)] == [5000, 2500, 1214, 800, 400, 250]


def test_welches_tau_die_regel_erfuellt():
    erfuellt = [(f, t) for f in K.FAMILIEN for t in C.TAUS if K.robustheit(f, t)["klausel1"] and K.robustheit(f, t)["klausel2"]]
    assert erfuellt == [("d_ts", 2500)]
    r = K.robustheit("d_ts", 2500)
    assert r["szenarien_ok"] == 8 and r["stationaer_zu_ts"] == pytest.approx(2.69, abs=0.015)
    assert K.verhaeltnis_zum_besten_tau("d_ts", 2500, "drift_0.03") == pytest.approx(1.72, abs=0.015)
    assert [s for s in C.ROBUSTHEIT_SZENARIEN if K.verhaeltnis_zum_besten_tau("d_ts", 2500, s) > 1.5] == ["drift_0.03"]
    assert max(K.robustheit("sw_ts", t)["szenarien_ok"] for t in C.TAUS) == 7
    for fam in ("sw_ucb", "d_ucb"):
        assert min(K.robustheit(fam, t)["stationaer_zu_ts"] for t in C.TAUS) >= 3.4
    assert K.robustheit("sw_ucb", 5000)["szenarien_ok"] == 9 and K.robustheit("d_ucb", 2500)["szenarien_ok"] == 9
    assert K.robustheit("sw_ucb", 2500)["szenarien_ok"] == 8


@lru_cache(maxsize=1)
def _gegen_tabelle():
    return json.loads((Path(__file__).resolve().parent.parent / C.GEGEN_DATEI).read_text(encoding="utf-8"))


def _neu(szenario, schluessel, seed):
    """Die 100 Läufe einer Zelle auf einem anderen Zufalls-Seed (aus bwa_gegenprobe.json; Stichproben unten neu gerechnet)."""
    return np.array(_gegen_tabelle()["seeds"][str(seed)][szenario][schluessel])


def test_die_gegen_seeds():
    assert C.GEGEN_SEEDS == (777, 1, 31337, 12345) and C.TABELLE_SEED not in C.GEGEN_SEEDS


def test_die_gegenprobe_ist_vollstaendig():
    d = _gegen_tabelle()
    assert (d["meta"]["T"], d["meta"]["laeufe"], d["meta"]["seeds"]) == (C.TABELLE_T, C.TABELLE_LAEUFE, list(C.GEGEN_SEEDS))
    for seed in C.GEGEN_SEEDS:
        zellen = {(s, k) for s, je in d["seeds"][str(seed)].items() for k in je}
        assert zellen == set(K.zellen_der_gegenprobe())
        assert all(len(_neu(s, k, seed)) == 100 for s, k in zellen)


# je Seed eine Stichprobe über alle Verfahrensarten der Gegenrechnung, Lauf für Lauf
GEGEN_STICHPROBE = [("drift_0.01", "d_ts:2500"), ("drift_0.03", "d_ts:120"), ("sprung_0", "ts"), ("sprung_0", "sw_ucb:5000"), ("sprung_0", "d_ucb:30"),
                    ("drift_0.003", CUS), ("drift_0.001", "ucb1"), ("drift_0.03", "d_ucb:inf")]


@pytest.mark.parametrize("seed", C.GEGEN_SEEDS)
def test_stichprobe_der_gegenprobe(seed):
    for s, k in GEGEN_STICHPROBE:
        e = V.simuliere(K.verfahren_zu(k, s), W.baue_welt(s, C.TABELLE_T, 5, seed), seed)
        assert np.allclose(e.dyn, _neu(s, k, seed)[:5], rtol=2e-3, atol=2.0), (s, k)


@pytest.mark.parametrize("seed", C.GEGEN_SEEDS)
def test_auf_anderen_seeds_faellt_d_thompson_2500_durch(seed):
    """In zwei Drift-Szenarien verfehlt D-Thompson mit τ = 2500 das 1,5-fache eines anderen τ: höchstens 7 von 9, die Regel ist nicht erfüllt."""
    for s, anderes in (("drift_0.01", 400), ("drift_0.03", 120)):
        assert _neu(s, "d_ts:2500", seed).mean() / _neu(s, f"d_ts:{anderes}", seed).mean() > 1.52


@pytest.mark.parametrize("seed", C.GEGEN_SEEDS)
def test_ucb_fenster_erfuellen_die_zweite_bedingung_auf_keinem_seed(seed):
    ts = _neu("sprung_0", "ts", seed).mean()
    for fam in ("sw_ucb", "d_ucb"):
        for t in C.TAUS:
            assert _neu("sprung_0", f"{fam}:{t}", seed).mean() / ts > C.ROBUST_STATIONAER + 0.2


def _cusum_in_se(szenario, seed):
    """CUSUM (h = 8, δ = 0,1) gegen das beste Verfahren ohne Vergessen, in Standardfehlern (positiv: CUSUM besser)."""
    if seed == C.TABELLE_SEED:
        return in_se(szenario, K.bestes(szenario, STATIONAER), CUS)
    lauf = {k: _neu(szenario, k, seed) for k in STATIONAER + [CUS]}
    bestes = min(STATIONAER, key=lambda k: lauf[k].mean())
    return L.abstand_in_se(*L.gepaart(lauf[bestes], lauf[CUS]))


@pytest.mark.parametrize("seed", (C.TABELLE_SEED,) + C.GEGEN_SEEDS)
def test_drift_nur_bei_001_auf_fuenf_seeds_stabil(seed):
    assert _cusum_in_se("drift_0.01", seed) > 4


@pytest.mark.parametrize("szenario,seed_dafuer,seed_dagegen", [("drift_0.001", 2026, 1), ("drift_0.003", 31337, 12345), ("drift_0.03", 1, 2026)])
def test_drift_sonst_haengt_das_urteil_am_seed(szenario, seed_dafuer, seed_dagegen):
    """Je Drift zwei Seeds mit verschiedenem Urteil (klar heißt: mehr als drei Standardfehler)."""
    a, b = _cusum_in_se(szenario, seed_dafuer), _cusum_in_se(szenario, seed_dagegen)
    urteil = lambda x: "cusum" if x > 3 else ("ohne" if x < -3 else "offen")
    assert urteil(a) != urteil(b), (a, b)


def test_die_schwelle_h_entscheidet_ebenso():
    h = lambda u, x: rund(f"sprung_{u}", f"rs_cusum:h{x}:d0.1:e0")
    assert (h(1, 4), h(3, 4), h(10, 32)) == (390, 425, 676)
    for u, x in ((1, 4), (3, 4), (10, 32)):
        s = f"sprung_{u}"
        assert in_se(s, K.bestes(s, STATIONAER), f"rs_cusum:h{x}:d0.1:e0") < -4
    assert [rund(f"sprung_{u}", "ucb1") for u in (1, 3)] == [285, 381] and rund("sprung_10", "ucb1") == 545
    for x in (8, 16):
        for u in (1, 3, 10):
            s = f"sprung_{u}"
            assert in_se(s, K.bestes(s, STATIONAER), f"rs_cusum:h{x}:d0.1:e0") > 3


def test_der_preis_der_empfindlichen_einstellung():
    assert rund("sichtbar", "rs_cusum:h4:d0.1:e0") == 391 and rund("sichtbar", "rs_cusum:h8:d0.03:e0") == 351 and rund("sichtbar", CUS) == 87
    assert rund("sprung_0", "rs_cusum:h4:d0.1:e0") == 371 and rund("sprung_0", CUS) == 49


def test_die_schmale_weite_hilft_nur_bei_seltenem_wandel():
    besser = [s for s in C.SZENARIEN if m(s, "sw_ucb:inf") < m(s, "ucb1")]
    assert [s for s in besser if s != "sichtbar"] == ["sprung_0", "sprung_1", "sprung_3", "drift_0.001", "drift_0.003"]
    for s in ("sprung_10", "sprung_30", "sprung_100", "drift_0.01", "drift_0.03"):
        assert m(s, "sw_ucb:inf") > m(s, "ucb1")


def test_abstand_02_gilt_bei_drift_nur_zu_beginn_und_der_nachbau_hat_drei_stationen():
    for s in ("drift_0.001", "drift_0.01"):
        theta = np.sort(W.baue_welt(s, C.TABELLE_T, 20, C.TABELLE_SEED).theta, axis=2)
        abstand = theta[:, :, -1] - theta[:, :, -2]
        assert np.allclose(abstand[0], C.ABSTAND) and abstand.mean() < 0.19
    nachbau = W.baue_welt("nachbau", C.TABELLE_T, 2, C.TABELLE_SEED)
    assert nachbau.K == 3 and np.allclose(np.diff(np.sort(nachbau.theta[0, 0]))[-1], 0.1)


def test_neustart_alle_2500_gewinnt_den_nachbau_nur_durch_den_zeitpunkt():
    """Kommt der zweite Wechsel 300 Runden später, ist der Vorsprung weg (30 Läufe reichen: der Abstand ist rund die Hälfte)."""
    welt = W.baue_welt("nachbau", C.TABELLE_T, 30, C.TABELLE_SEED)
    theta, wechsel = welt.theta.copy(), welt.wechsel.copy()
    theta[5000:5300, :, 2] = 0.9
    wechsel[5000], wechsel[5300] = False, True
    spaeter = W.Welt(theta, wechsel, True)
    lauf = {k: V.simuliere(K.verfahren_zu(k, "nachbau"), spaeter, C.TABELLE_SEED).dyn.mean() for k in ("rs_per:2500", "sw_ts:800")}
    assert m("nachbau", "rs_per:2500") < m("nachbau", "sw_ts:800") and lauf["rs_per:2500"] > 1.2 * lauf["sw_ts:800"]


def test_ein_festes_kleines_tau_ist_weit_vom_besten_entfernt():
    assert K.robustheit("sw_ts", 400)["groesste"] == pytest.approx(4.15, abs=0.015)
    assert max(K.verhaeltnis_zum_besten_tau("sw_ts", 30, s) for s in C.ROBUSTHEIT_SZENARIEN) == pytest.approx(15.9, abs=0.05)


def test_ucb_fenster_gegen_die_stationaeren_ucb_kontrollen():
    """SW-/D-UCB mit dem besten τ schlagen die beste UCB-Kontrolle nicht bei 1 bis 30 Sprüngen, wohl aber bei Drift ab 0,003."""
    def diff(s):
        fen = K.bestes(s, [f"{f}:{t}" for f in ("sw_ucb", "d_ucb") for t in C.TAUS])
        return in_se(s, K.bestes(s, UCB_STATIONAER), fen)
    assert all(diff(f"sprung_{u}") < 0 for u in (1, 3, 10, 30))
    assert diff("sprung_100") < 3
    assert diff("drift_0.01") > 3 and diff("drift_0.03") > 3


def test_bemerkung_9_ist_in_diesem_vehikel_schlechter_als_ucb1():
    assert [rund(f"sprung_{u}", "sw_ucb_bem9") for u in (1, 3, 10, 30, 100)] == [574, 773, 1018, 1235, 1459]
    assert [rund(f"sprung_{u}", "ucb1") for u in (1, 3, 10, 30, 100)] == [285, 381, 545, 717, 1015]


# ---------------------------------------------------------------- Sichtbar, verdeckt, Nachbau

VERSUCH = {
    "sichtbar": {"ts": 533, "ucb1": 281, "sw_ts:1214": 253, "sw_ucb:1214": 386, CUS: 87, "rs_cusum:h8:d0.1:e0.02": 123, "rs_orakel": 66},
    "verdeckt": {"ts": 757, "ucb1": 201, "sw_ts:1214": 174, "sw_ucb:1214": 346, CUS: 677, "rs_cusum:h8:d0.1:e0.02": 607, "rs_orakel": 46},
    "nachbau": {"ts": 758, "ucb1": 602, "sw_ts:1214": 257, "sw_ucb:1214": 293, CUS: 370, "rs_cusum:h8:d0.1:e0.02": 346, "rs_orakel": 63},
}


@pytest.mark.parametrize("s", list(VERSUCH))
def test_tabelle_sichtbar_verdeckt_nachbau(s):
    assert {k: rund(s, k) for k in VERSUCH[s]} == VERSUCH[s]


def test_der_detektor_sieht_den_verdeckten_sprung_schlechter():
    assert in_se("verdeckt", CUS, "sw_ts:1214") == pytest.approx(12.6, abs=0.15)
    assert K.neustarts("verdeckt", CUS) == pytest.approx(0.66, abs=0.01) and K.neustarts("sichtbar", CUS) == pytest.approx(1.34, abs=0.01)
    assert rund("verdeckt", "rs_cusum:h4:d0.1:e0") == 221 and rund("verdeckt", "rs_cusum:h8:d0.03:e0") == 219
    assert K.neustarts("verdeckt", "rs_cusum:h4:d0.1:e0") == pytest.approx(7.95, abs=0.04) and K.neustarts("verdeckt", "rs_cusum:h8:d0.03:e0") == pytest.approx(6.8, abs=0.04)
    assert int(round(float(np.median(K.dyn("verdeckt", CUS))))) == 680 and int(round(float(np.median(K.dyn("sichtbar", CUS))))) == 83
    assert int((K.dyn("verdeckt", CUS) > 500).sum()) == 59 and int((K.dyn("sichtbar", CUS) > 500).sum()) == 0


def test_nachbau_fenster():
    assert rund("nachbau", "sw_ts:800") == 237 and rund("nachbau", "d_ucb:400") == 631
    assert rund("nachbau", "d_ucb:1214") == 461 and rund("nachbau", "sw_ucb:1214") == 293


# ---------------------------------------------------------------- README und App nennen dieselben Werte

def test_regret_nie_negativ_gegen_die_beste_station_je_runde():
    for s in C.SZENARIEN:
        for k in K.lade()["szenarien"][s]:
            assert K.dyn(s, k).min() >= -0.01


def test_orakel_neustart_ist_bei_sprungwelten_nie_viel_schlechter_als_thompson():
    for s in ("sprung_1", "sprung_3", "sprung_10", "sprung_30", "sprung_100"):
        assert m(s, "rs_orakel") < m(s, "ts")


def test_zahlenformat_in_der_app():
    assert L.zahl(m("sprung_10", "ts")) == "1 236"
