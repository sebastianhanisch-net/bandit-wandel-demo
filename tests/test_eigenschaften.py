"""Eigenschaften der Welt und der Verfahren: Regret-Vorzeichen, Sprungzeiten, neue beste Station, τ ≥ T ist die Kontrolle, Verschachtelung der Läufe."""

import numpy as np
import pytest

import bwa_constants as C
import bwa_verfahren as V
import bwa_welt as W

SZENARIEN = list(C.SZENARIEN)
VERFAHREN = [V.Verfahren("ts"), V.Verfahren("ucb1"), V.Verfahren("sw_ucb", tau=60), V.Verfahren("d_ucb", tau=60), V.Verfahren("sw_ts", tau=60), V.Verfahren("d_ts", tau=60),
             V.Verfahren("rs_per", tau=100), V.Verfahren("rs_cusum")]


@pytest.mark.parametrize("szenario", SZENARIEN)
def test_welt_raten_liegen_in_den_grenzen_und_dynamischer_regret_ist_nie_kleiner_als_statischer(szenario):
    welt = W.baue_welt(szenario, 1500, 6, 3)
    assert welt.theta.min() >= C.KLEMME_LO - 1e-12 and welt.theta.max() <= C.KLEMME_HI + 1e-12
    for v in (V.Verfahren("ts"), V.Verfahren("ucb1"), V.Verfahren("sw_ts", tau=120)):
        e = V.simuliere(v, welt, 3)
        assert (e.dyn >= -1e-9).all() and (e.fest <= e.dyn + 1e-9).all()


@pytest.mark.parametrize("U", [1, 3, 10, 100])
def test_sprung_hat_genau_u_wechsel_und_jedes_mal_eine_andere_beste_station(U):
    welt = W.baue_welt(f"sprung_{U}", 4000, 10, 11)
    assert welt.wechsel.sum(axis=0).tolist() == [U] * 10
    assert W.wechsel_der_besten(welt).tolist() == [U] * 10
    am = welt.theta.argmax(axis=2)
    for r in range(10):
        for t in np.flatnonzero(welt.wechsel[:, r]):
            assert am[t, r] != am[t - 1, r]


def test_nach_jedem_sprung_ist_der_abstand_genau_02():
    welt = W.baue_welt("sprung_30", 3000, 5, 7)
    s = np.sort(welt.theta, axis=2)
    assert np.allclose(s[:, :, -1] - s[:, :, -2], C.ABSTAND)


def test_sprungzeiten_sind_ueber_u_verschachtelt_und_verschieden():
    a, b = W.sprungzeiten(5, 1000, 4, 3), W.sprungzeiten(5, 1000, 4, 10)
    for r in range(4):
        assert set(a[r]) <= set(b[r]) and len(set(b[r])) == 10 and min(b[r]) >= 1 and max(b[r]) <= 999


def test_laeufe_sind_unabhaengig_von_ihrer_anzahl():
    """Die ersten 4 Läufe eines Aufrufs mit 12 Läufen gleichen einem Aufruf mit 4 Läufen: Welt und Züge."""
    for szenario in ("sprung_3", "drift_0.01", "verdeckt"):
        gross, klein = W.baue_welt(szenario, 800, 12, 9), W.baue_welt(szenario, 800, 4, 9)
        assert np.array_equal(gross.theta[:, :4], klein.theta)
        for v in (V.Verfahren("sw_ts", tau=60), V.Verfahren("rs_cusum")):
            a, b = V.simuliere(v, gross, 9), V.simuliere(v, klein, 9)
            assert np.allclose(a.dyn[:4], b.dyn)


def test_tau_mindestens_t_gleicht_ohne_vergessen():
    """SW-UCB und SW-Thompson mit τ ≥ T vergessen nichts: dieselben Züge wie die Kontrolle bzw. wie stationäres Thompson."""
    welt = W.baue_welt("sprung_10", 1200, 5, 2)
    for a, b in ((V.Verfahren("sw_ucb", tau=5000), V.Verfahren("sw_ucb")), (V.Verfahren("sw_ts", tau=5000), V.Verfahren("ts")), (V.Verfahren("rs_per", tau=5000), V.Verfahren("ts"))):
        x, y = V.simuliere(a, welt, 2, record=True), V.simuliere(b, welt, 2, record=True)
        assert np.array_equal(x.aktionen, y.aktionen)


def test_ohne_sprung_ist_der_orakel_neustart_stationaeres_thompson():
    welt = W.baue_welt("sprung_0", 1500, 5, 2)
    a, b = V.simuliere(V.Verfahren("rs_orakel"), welt, 2, record=True), V.simuliere(V.Verfahren("ts"), welt, 2, record=True)
    assert np.array_equal(a.aktionen, b.aktionen) and a.neustarts.sum() == 0


def test_orakel_neustart_zaehlt_genau_die_spruenge():
    for U in (1, 10):
        welt = W.baue_welt(f"sprung_{U}", 2000, 6, 1)
        assert V.simuliere(V.Verfahren("rs_orakel"), welt, 1).neustarts.tolist() == [U] * 6


def test_periodischer_neustart_zaehlt_die_perioden():
    welt = W.baue_welt("sprung_0", 1000, 3, 1)
    assert V.simuliere(V.Verfahren("rs_per", tau=100), welt, 1).neustarts.tolist() == [9] * 3


def test_kurve_ist_monoton_und_endet_beim_regret():
    welt = W.baue_welt("sprung_3", 2000, 4, 1)
    for v in VERFAHREN:
        e = V.simuliere(v, welt, 1)
        assert e.zeiten[-1] == 2000 and np.allclose(e.kurve[-1], e.dyn) and (np.diff(e.kurve, axis=0) >= -1e-9).all()


def test_nachbau_folgt_dem_text():
    w = W.baue_welt("nachbau", 10000, 2, 1)
    assert w.K == 3 and w.theta[0, 0].tolist() == [0.5, 0.3, 0.4] and w.theta[2999, 0, 2] == 0.4 and w.theta[3000, 0, 2] == 0.9 and w.theta[4999, 0, 2] == 0.9
    assert w.theta[5000, 0, 2] == 0.4 and np.flatnonzero(w.wechsel[:, 0]).tolist() == [3000, 5000]


def test_verdeckter_und_sichtbarer_sprung_unterscheiden_sich_nur_in_den_werten():
    verd, sicht = W.baue_welt("verdeckt", 4000, 20, 3), W.baue_welt("sichtbar", 4000, 20, 3)
    assert np.array_equal(verd.wechsel, sicht.wechsel)
    for r in range(20):
        t = int(np.flatnonzero(verd.wechsel[:, r])[0])
        assert 800 <= t < 2400
        vor = verd.theta[t - 1, r]
        alt = int(vor.argmax())
        neu_v, neu_s = verd.theta[t, r], sicht.theta[t, r]
        j = int(neu_v.argmax())
        assert j != alt and int(neu_s.argmax()) == j
        assert neu_v[alt] == vor[alt]                              # verdeckt: die alte beste bleibt wie sie war
        assert neu_s[alt] == vor[j] and neu_s[j] == vor[alt]       # sichtbar: Werte vertauscht
        assert neu_v[j] == pytest.approx(min(vor[alt] + C.ABSTAND, C.KLEMME_HI))


def test_drift_reflektiert_und_wechselt_die_beste_station():
    welt = W.baue_welt("drift_0.03", 3000, 10, 1)
    assert welt.theta.min() >= C.DRIFT_LO - 1e-12 and welt.theta.max() <= C.DRIFT_HI + 1e-12
    assert W.wechsel_der_besten(welt).min() > 10 and not welt.wechsel.any() and not welt.sprungwelt


def test_cusum_neustartet_bei_hoher_schwelle_nie():
    welt = W.baue_welt("sprung_10", 2000, 5, 1)
    a = V.simuliere(V.Verfahren("rs_cusum", h=10**9), welt, 1, record=True)
    b = V.simuliere(V.Verfahren("ts"), welt, 1, record=True)
    assert a.neustarts.sum() == 0 and np.array_equal(a.aktionen, b.aktionen)
