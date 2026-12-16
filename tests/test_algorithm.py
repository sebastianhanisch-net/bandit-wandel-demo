"""Handrechnung mit Brüchen: SW-UCB nach vier Zügen, dynamischer und statischer Regret, die Fensterlänge nach Bemerkung 9, CUSUM-Schritte."""

import math
from fractions import Fraction

import numpy as np
import pytest

import bwa_constants as C
import bwa_karte as K
import bwa_rng as R
import bwa_verfahren as V


def test_sw_ucb_index_der_handrechnung():
    """τ = 3, Züge (1, 2, 1, 1), Belohnungen (1, 0, 1, 0): das Fenster vor Runde 5 ist (2, 1, 1) mit Belohnungen (0, 1, 0)."""
    zuege, belohnungen = [0, 1, 0, 0], [1, 0, 1, 0]
    fenster = list(zip(zuege, belohnungen))[-3:]
    cnt = np.array([[sum(1 for a, _ in fenster if a == k) for k in (0, 1)]], dtype=float)
    sm = np.array([[sum(r for a, r in fenster if a == k) for k in (0, 1)]], dtype=float)
    assert cnt.tolist() == [[2.0, 1.0]] and sm.tolist() == [[1.0, 0.0]]
    idx = V.index_sw_ucb(cnt, sm, 4, 3)[0]
    xi = Fraction(3, 5)
    assert idx[0] == pytest.approx(float(Fraction(1, 2)) + math.sqrt(float(xi) * math.log(3) / 2))
    assert idx[1] == pytest.approx(0 + math.sqrt(float(xi) * math.log(3) / 1))
    assert round(float(idx[0]), 4) == 1.0741 and round(float(idx[1]), 4) == 0.8119


def test_ucb1_und_d_ucb_index_von_hand():
    cnt, sm = np.array([[4.0, 1.0, 0.0]]), np.array([[1.0, 1.0, 0.0]])
    u = V.index_ucb1(cnt, sm, 5)[0]
    assert u[0] == pytest.approx(0.25 + math.sqrt(2 * math.log(5) / 4)) and u[1] == pytest.approx(1.0 + math.sqrt(2 * math.log(5)))
    assert u[2] == np.inf
    d = V.index_d_ucb(cnt, sm)[0]
    assert d[0] == pytest.approx(0.25 + 2 * math.sqrt(C.XI * math.log(5) / 4)) and d[2] == np.inf


def test_regret_der_zwei_haelften(zwei_haelften):
    """„Immer Station 1“: dynamisch 2, statisch 0. „1, 1, 2, 2“: dynamisch 0, statisch −2 (besser als jede feste Station)."""
    theta = zwei_haelften.theta[:, 0, :]
    for plan, dyn_soll, fest_soll in (([0, 0, 0, 0], 2.0, 0.0), ([0, 0, 1, 1], 0.0, -2.0)):
        ertrag = sum(theta[t, a] for t, a in enumerate(plan))
        dyn = theta.max(axis=1).sum() - ertrag
        fest = theta.sum(axis=0).max() - ertrag
        assert (dyn, fest) == (dyn_soll, fest_soll)


def test_orakel_neustart_findet_beide_haelften(zwei_haelften):
    """Thompson mit Neustart in Runde 3: die Buchführung trennt die Hälften, dynamischer und statischer Regret hängen an den gewählten Stationen."""
    e = V.simuliere(V.Verfahren("rs_orakel"), zwei_haelften, 5, record=True)
    theta = zwei_haelften.theta[:, 0, :]
    ertrag = sum(theta[t, int(e.aktionen[t, 0])] for t in range(4))
    assert e.dyn[0] == theta.max(axis=1).sum() - ertrag and e.fest[0] == theta.sum(axis=0).max() - ertrag
    assert e.neustarts[0] == 1


def test_bemerkung_9_fensterlaenge():
    """τ = 2 B sqrt(T ln T / Υ) mit B = 1, T = 10 000."""
    assert [K.bem9_tau(10000, u) for u in (1, 3, 10, 30, 100)] == [607, 350, 192, 111, 61]
    assert K.bem9_tau(10000, 1) == round(2 * math.sqrt(10000 * math.log(10000)))


def test_cusum_schritte_von_hand(zwei_haelften):
    """Die Kumulierten nach dem Skript: up = max(0, up + x − δ), dn = max(0, dn − x − δ), x = r − Mittel; erst ab 20 Beobachtungen."""
    up = dn = 0.0
    delta = Fraction(1, 10)
    mittel = Fraction(1, 2)
    folge = [1, 1, 1]
    stand = []
    for r in folge:
        x = r - mittel
        up = max(Fraction(0), Fraction(up) + x - delta)
        dn = max(Fraction(0), Fraction(dn) - x - delta)
        stand.append((up, dn))
    assert stand == [(Fraction(2, 5), 0), (Fraction(4, 5), 0), (Fraction(6, 5), 0)]
    assert C.CUSUM_NMIN == 20


def test_splitmix_gleich_dem_skalaren_generator():
    seed = 12345
    zustand = seed
    ref = []
    for _ in range(5):
        zustand = (zustand + 0x9E3779B97F4A7C15) & R.MASK
        z = ((zustand ^ (zustand >> 30)) * 0xBF58476D1CE4E5B9) & R.MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & R.MASK
        ref.append(z ^ (z >> 31))
    assert [int(v) for v in R.splitmix_u64(seed, np.arange(5))] == ref
    assert [R.splitmix_skalar(seed, i) for i in range(5)] == ref
    for i in (0, 1, 7, 1000, 2**40 + 3):
        assert int(R.splitmix_u64(99, np.array([i]))[0]) == R.splitmix_skalar(99, i)


def test_uniform_liegt_offen_in_0_1_und_ist_zaehlerbasiert():
    u = R.uniform(7, np.arange(10000))
    assert u.min() > 0 and u.max() < 1 and abs(u.mean() - 0.5) < 0.01
    assert u[5000] == R.uniform(7, np.array([5000]))[0]


def test_schluessel_sind_fuer_stroeme_laeufe_und_arme_verschieden():
    k = {int(R.schluessel(s, l, a)) for s in range(8) for l in (0, 1, 2**19) for a in (0, 1, 255)}
    assert len(k) == 8 * 3 * 3
