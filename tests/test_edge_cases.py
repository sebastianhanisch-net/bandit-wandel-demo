"""Randfälle: kleinste und größte Horizonte, ein Lauf, extreme Parameter."""

import numpy as np
import pytest

import bwa_constants as C
import bwa_lauf as L
import bwa_verfahren as V
import bwa_welt as W


@pytest.mark.parametrize("szenario", C.SZENARIEN)
def test_kleinster_horizont_und_ein_lauf(szenario):
    welt = W.baue_welt(szenario, C.T_MIN, 1, 0)
    for name in C.VERFAHREN:
        if L.anwendbar(name, welt.sprungwelt):
            e = V.simuliere(L.baue(name, C.TAUS[0], C.H_WERTE[0], C.DELTA_WERTE[0], True), welt, 0)
            assert np.isfinite(e.dyn).all() and e.dyn.shape == (1,)
            assert L.mittel_se(e.dyn)[1] == 0.0


def test_tau_groesser_als_t_und_tau_eins_plus():
    welt = W.baue_welt("sprung_3", 1000, 3, 0)
    for tau in (2, 5000):
        for art in ("sw_ucb", "d_ucb", "sw_ts", "d_ts", "rs_per"):
            assert np.isfinite(V.simuliere(V.Verfahren(art, tau=tau), welt, 0).dyn).all()


def test_mehr_spruenge_als_runden_werden_gedeckelt():
    welt = W.baue_welt("sprung_100", 50, 2, 0)
    assert welt.wechsel.sum(axis=0).tolist() == [49, 49]


def test_groesste_seeds_und_verschiedene_seeds_geben_verschiedene_welten():
    a, b = W.baue_welt("sprung_3", 1000, 2, C.SEED_MAX), W.baue_welt("sprung_3", 1000, 2, 0)
    assert not np.array_equal(a.theta, b.theta)
    assert np.array_equal(a.theta, W.baue_welt("sprung_3", 1000, 2, C.SEED_MAX).theta)


def test_pruefzeiten_enden_bei_t():
    for t in (1000, 1500, 10000, 7):
        z = V.pruefzeiten(t)
        assert z[-1] == t and (np.diff(z) > 0).all()
