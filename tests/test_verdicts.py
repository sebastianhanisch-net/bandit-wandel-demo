"""Verdikte an handgesetzten Werten: Schwellen, Gleichstand, ein Verfahren, keines, negativer statischer Regret."""

from dataclasses import dataclass

import numpy as np
import pytest

import bwa_constants as C
import bwa_karte as K
import bwa_lauf as L
import bwa_urteile as U


@dataclass
class E:
    dyn: np.ndarray
    fest: np.ndarray


def _e(dyn, fest=None):
    dyn = np.array(dyn, dtype=float)
    return E(dyn, np.array(dyn if fest is None else fest, dtype=float))


NAMEN = {"ts": "Thompson", "ucb1": "UCB1"}


def test_ohne_verfahren_und_mit_einem():
    assert U.verdikt_lauf({}, {}, 5)[0] == "info"
    art, text = U.verdikt_lauf(NAMEN, {"ts": _e([10, 12, 14])}, 3)
    assert art == "info" and "12" in text and "Nur ein Verfahren" in text


def test_klarer_sieger_ab_mehr_als_drei_standardfehlern():
    a, b = _e([10, 11, 12, 13]), _e([30, 31, 33, 33])
    art, text = U.verdikt_lauf(NAMEN, {"ts": b, "ucb1": a}, 4)
    assert art == "success" and text.startswith("**UCB1**") and "12" in text and "32" in text


def test_kein_klarer_sieger_bei_grosser_streuung():
    art, text = U.verdikt_lauf(NAMEN, {"ts": _e([0, 100, 0, 100]), "ucb1": _e([100, 0, 105, 0])}, 4)
    assert art == "info" and "Kein klarer Sieger" in text


def test_gleiche_werte_sind_gleichstand_und_kein_sieger():
    art, text = U.verdikt_lauf(NAMEN, {"ts": _e([5, 5, 5]), "ucb1": _e([5, 5, 5])}, 3)
    assert art == "info" and "Gleichstand" in text
    art, text = U.verdikt_lauf(NAMEN, {"ts": _e([0, 0]), "ucb1": _e([0, 0])}, 2)
    assert art == "info" and "Gleichstand" in text


def test_konstante_differenz_ohne_streuung_ist_ein_klarer_sieger():
    art, text = U.verdikt_lauf(NAMEN, {"ts": _e([5, 6, 7]), "ucb1": _e([7, 8, 9])}, 3)
    assert art == "success" and "beliebig viele" in text


def test_schwelle_genau_drei_standardfehler_reicht_nicht():
    """Differenzen 2, 4: Mittel 3, Standardfehler 1 -> genau 3 Standardfehler, nicht mehr als die Schwelle."""
    a, b = _e([0, 0]), _e([2, 4])
    diff, se = L.gepaart(b.dyn, a.dyn)
    assert (diff, se) == (3.0, pytest.approx(1.0)) and C.SIGNIFIKANT_SE == 3.0
    art, _ = U.verdikt_lauf(NAMEN, {"ts": b, "ucb1": a}, 2)
    assert art == "info"


def test_warnung_bei_negativem_statischem_regret():
    assert U.verdikt_statisch(NAMEN, {"ts": _e([5, 5], [1, 1])}) is None
    art, text = U.verdikt_statisch(NAMEN, {"ts": _e([100, 120], [-10, -20]), "ucb1": _e([10, 10], [2, 2])})
    assert art == "warning" and "Thompson" in text and "-15" in text and "110" in text


def test_zahlenformat():
    assert L.zahl(1234.5, 1) == "1 234,5" and L.zahl(-650.4) == "-650" and L.zahl(0.2, 2) == "0,20"


def test_abstand_in_standardfehlern():
    assert L.abstand_in_se(3, 1) == 3 and L.abstand_in_se(0, 0) == 0 and L.abstand_in_se(1, 0) == float("inf")


def test_rangfolge_bricht_gleichstand_nach_der_auswahlliste():
    assert L.rangfolge({"ucb1": _e([1, 1]), "ts": _e([1, 1])}) == ["ts", "ucb1"]
    assert L.rangfolge({"ucb1": _e([1, 1]), "ts": _e([2, 2])}) == ["ucb1", "ts"]


@pytest.mark.parametrize("szenario", C.SZENARIEN)
def test_verdikt_zur_karte_folgt_der_schwelle(szenario):
    zeile = K.karte_zeile(szenario)
    art, text = U.verdikt_karte_zeile(zeile)
    klar = zeile["in_se"] > C.SIGNIFIKANT_SE
    assert art == ("success" if klar else "info")
    assert ("liegt" in text and "vorn" in text) if klar else ("nicht klar getrennt" in text)


def test_verdikt_zum_tau_sagt_wenn_das_beste_am_rand_liegt():
    art, text = U.verdikt_tau("sprung_0")
    assert art == "info" and "am Rand des Gitters" in text and "SW-Thompson: τ = 5000" in text
    _, text = U.verdikt_tau("sprung_10")
    assert "SW-Thompson: τ = 400" in text and "Bei D-UCB liegt" in text


def test_verdikt_zum_tau_sagt_wenn_ohne_vergessen_besser_ist():
    _, text = U.verdikt_tau("sprung_0")
    assert "Ohne Vergessen (τ = ∞) ist hier sogar besser" in text and "SW-UCB" in text.split("Ohne Vergessen")[1]
    assert U.verdikt_tau("sprung_100")[1].endswith("jedes τ des Gitters bei: SW-UCB.")
    assert "Ohne Vergessen" not in U.verdikt_tau("drift_0.03")[1]


def test_verdikt_zum_tau_nennt_den_zufallstreffer_im_nachbau():
    assert "kein Befund" in U.verdikt_tau("nachbau")[1]
    assert "kein Befund" not in U.verdikt_tau("sprung_3")[1]


def test_verdikt_statisch_sagt_nicht_dass_es_schlecht_ist():
    _, text = U.verdikt_statisch(NAMEN, {"ts": _e([30, 30], [-5, -5])})
    assert "Das allein heißt noch nicht, dass es gut ist" in text and "Das heißt nicht gut" not in text
