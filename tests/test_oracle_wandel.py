"""Orakel: eine zweite, rein skalare Umsetzung aller Verfahren (mit Listen, ohne Array-Tricks) zieht dieselben Zufallszahlen einzeln nach und muss dieselben Züge liefern.

Unabhängigkeit: Fenster werden aus der Zugliste der letzten τ Runden neu gezählt, abgezinste Zähler als Summe γ^(t-1-s) über die ganze Geschichte, der Detektor nach der Formel im Skript."""

import math

import numpy as np
import pytest
from scipy.special import betaincinv

import bwa_constants as C
import bwa_rng as R
import bwa_verfahren as V
import bwa_welt as W

SEED = 4711
T = 260
LAEUFE = 3


def _u(strom, lauf, arm, nummer):
    idx = (((strom << 28) | (lauf << 8) | arm) << 32) + nummer
    return (R.splitmix_skalar(SEED, idx) >> 11) / float(1 << 53) + 0.5 / float(1 << 53)


def _referenz(v: V.Verfahren, theta, wechsel, lauf):
    """theta (T, K), wechsel (T,) eines Laufs; Rückgabe: Züge, dynamischer Regret, Neustarts."""
    K = theta.shape[1]
    zuege, belohnungen = [], []
    up, dn = [0.0] * K, [0.0] * K
    start, neustarts, reg = 0, 0, 0.0
    for t in range(len(theta)):
        if v.art == "rs_per" and t > 0 and t % v.tau == 0:
            start, neustarts = t, neustarts + 1
        if v.art == "rs_orakel" and wechsel[t]:
            start, neustarts = t, neustarts + 1
        letzte = range(start, t)
        if v.art in ("sw_ucb", "sw_ts") and v.tau is not None:
            letzte = range(max(start, t - v.tau), t)
        g = 1.0
        if v.art in ("d_ucb", "d_ts") and v.tau is not None:
            g = 1.0 - 1.0 / v.tau
        cnt, sm = [0.0] * K, [0.0] * K
        for s in letzte:
            w = g ** (t - 1 - s)
            cnt[zuege[s]] += w
            sm[zuege[s]] += w * belohnungen[s]
        if v.art == "ucb1":
            werte = [math.inf if cnt[k] == 0 else sm[k] / cnt[k] + math.sqrt(2 * math.log(max(t, 1)) / cnt[k]) for k in range(K)]
        elif v.art == "sw_ucb":
            n = min(t, v.tau) if v.tau is not None else t
            werte = [math.inf if cnt[k] == 0 else sm[k] / cnt[k] + math.sqrt(C.XI * math.log(max(n, 1)) / cnt[k]) for k in range(K)]
        elif v.art == "d_ucb":
            ges = max(sum(cnt), 1.0)
            werte = [math.inf if cnt[k] <= C.D_UCB_NULL else sm[k] / cnt[k] + 2 * math.sqrt(C.XI * math.log(ges) / cnt[k]) for k in range(K)]
        else:
            werte = [float(betaincinv(1 + max(sm[k], 0.0), 1 + max(cnt[k] - sm[k], 0.0), _u(R.THOMPSON, lauf, k, t))) for k in range(K)]
        a = werte.index(max(werte))
        if v.art == "rs_cusum" and v.erkunden > 0 and _u(R.ERKUNDEN, lauf, 0, t) < v.erkunden:
            a = min(int(_u(R.ERKUNDEN_ARM, lauf, 0, t) * K), K - 1)
        r = 1.0 if _u(R.MUENZE, lauf, 0, t) < theta[t, a] else 0.0
        reg += max(theta[t]) - theta[t, a]
        zuege.append(a)
        belohnungen.append(r)
        if v.art == "rs_cusum":
            vorher = [zuege[s] for s in range(start, t)]
            na = vorher.count(a)
            if na >= C.CUSUM_NMIN:
                summe = sum(belohnungen[s] for s in range(start, t) if zuege[s] == a)
                x = r - summe / na
                up[a], dn[a] = max(0.0, up[a] + x - v.delta), max(0.0, dn[a] - x - v.delta)
            else:
                up[a] = dn[a] = 0.0
            if up[a] > v.h or dn[a] > v.h:
                start, neustarts = t + 1, neustarts + 1
                up, dn = [0.0] * K, [0.0] * K
    return zuege, reg, neustarts


VERFAHREN = [
    V.Verfahren("ucb1"), V.Verfahren("ts"), V.Verfahren("sw_ucb", tau=30), V.Verfahren("sw_ucb", tau=None), V.Verfahren("d_ucb", tau=30), V.Verfahren("d_ucb", tau=None),
    V.Verfahren("sw_ts", tau=30), V.Verfahren("d_ts", tau=30), V.Verfahren("rs_per", tau=50), V.Verfahren("rs_orakel"), V.Verfahren("rs_cusum", h=2.0, delta=0.05),
    V.Verfahren("rs_cusum", h=2.0, delta=0.05, erkunden=0.05),
]


@pytest.mark.parametrize("verfahren", VERFAHREN, ids=lambda v: f"{v.art}-{v.tau}-{v.erkunden}")
@pytest.mark.parametrize("szenario", ["sprung_3", "drift_0.03"])
def test_gleiche_zuege_wie_die_skalare_referenz(verfahren, szenario):
    welt = W.baue_welt(szenario, T, LAEUFE, SEED)
    erg = V.simuliere(verfahren, welt, SEED, record=True)
    for lauf in range(LAEUFE):
        zuege, reg, neustarts = _referenz(verfahren, welt.theta[:, lauf], welt.wechsel[:, lauf], lauf)
        assert erg.aktionen[:, lauf].tolist() == zuege
        assert erg.dyn[lauf] == pytest.approx(reg, abs=1e-9)
        assert erg.neustarts[lauf] == neustarts


def test_die_referenz_loest_beim_detektor_wirklich_neustarts_aus():
    """Gegen einen Scheintest: bei der kleinen Schwelle muss mindestens ein Lauf einen Alarm haben."""
    welt = W.baue_welt("sprung_3", T, LAEUFE, SEED)
    erg = V.simuliere(V.Verfahren("rs_cusum", h=2.0, delta=0.05), welt, SEED)
    assert erg.neustarts.sum() > 0


def test_dynamischer_und_statischer_regret_gegen_eine_nachrechnung_ueber_alle_festen_stationen():
    welt = W.baue_welt("sprung_10", 500, 4, SEED)
    erg = V.simuliere(V.Verfahren("ts"), welt, SEED, record=True)
    for lauf in range(4):
        th, akt = welt.theta[:, lauf], erg.aktionen[:, lauf]
        ertrag = sum(th[t, akt[t]] for t in range(500))
        assert erg.dyn[lauf] == pytest.approx(sum(max(th[t]) for t in range(500)) - ertrag)
        assert erg.fest[lauf] == pytest.approx(max(sum(th[t, k] for t in range(500)) for k in range(5)) - ertrag)


def test_das_beta_quantil_gleicht_bei_aeusseren_parametern_der_gleichverteilung():
    """Beta(1, 1) ist die Gleichverteilung: das Quantil gibt die Gleichverteilte zurück."""
    u = R.uniform(1, np.arange(1000))
    assert np.allclose(R.beta(1.0, 1.0, u), u)
