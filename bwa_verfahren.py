"""Die Verfahren, alle Läufe gleichzeitig als Array; nur die Runde ist eine Schleife.

Stationär: Thompson Sampling (Beta(1,1)) und UCB1 (Weite sqrt(2 ln t / n)), wie in der Bandit-Demo.
Mit Gedächtnislänge τ: SW-UCB und D-UCB nach Garivier und Moulines (arXiv-Fassung v1; B = 1, ξ = 0,6, Zerfall γ = 1 - 1/τ), dazu als eigene Übertragung Thompson auf Fenster- und abgezinsten Zählern.
Neustarts (alle auf Thompson): alle τ Runden; nach Alarm eines einfachen CUSUM-Detektors auf der gewählten Station (eigene Übertragung); bei den wahren Sprungzeiten (Orakel, nur Vergleich).
Gleichstand: der kleinste Index gewinnt (exakter Vergleich). Unbesuchte Stationen haben den Index unendlich. Die Münzwürfe sind für alle Verfahren dieselben (gemeinsame Zufallszahlen)."""

from dataclasses import dataclass

import numpy as np

import bwa_constants as C
import bwa_rng as R
from bwa_welt import Welt


@dataclass(frozen=True)
class Verfahren:
    art: str                  # ts, ucb1, sw_ucb, d_ucb, sw_ts, d_ts, rs_per, rs_cusum, rs_orakel
    tau: int | None = None    # Gedächtnislänge (Fenster, 1 - 1/tau, Periode); None = unendlich
    h: float = 8.0            # Schwelle des Detektors
    delta: float = 0.1        # Toleranz des Detektors
    erkunden: float = 0.0     # Anteil gleichverteilter Zwangserkundung beim Detektor


@dataclass(frozen=True)
class Ergebnis:
    dyn: np.ndarray           # (Läufe,) dynamisches Pseudo-Regret bei T
    fest: np.ndarray          # (Läufe,) statisches Pseudo-Regret bei T (kann negativ sein)
    neustarts: np.ndarray     # (Läufe,) Zahl der Neustarts
    zeiten: np.ndarray        # Runden der Zwischenstände
    kurve: np.ndarray         # (len(zeiten), Läufe) dynamisches Regret an diesen Runden
    aktionen: np.ndarray | None  # (T, Läufe) gewählte Station, nur mit record=True


def pruefzeiten(T: int) -> np.ndarray:
    schritt = max(1, T // 100)
    z = np.arange(schritt, T + 1, schritt)
    return z if len(z) and z[-1] == T else np.append(z, T)


def index_ucb1(cnt, sm, t):
    """UCB1: Mittel + sqrt(2 ln t / n), t = Zahl der bisher gespielten Runden."""
    n = np.maximum(cnt, 1)
    return np.where(cnt > 0, sm / n + np.sqrt(2.0 * np.log(max(t, 1)) / n), np.inf)


def index_sw_ucb(cnt, sm, t, tau):
    """SW-UCB: Fenstermittel + sqrt(ξ ln(min(t, τ)) / N_τ)."""
    lt = np.log(max(min(t, tau) if tau is not None else t, 1))
    n = np.maximum(cnt, 1)
    return np.where(cnt > 0.5, sm / n + np.sqrt(C.XI * lt / n), np.inf)


def index_d_ucb(cnt, sm):
    """D-UCB: abgezinstes Mittel + 2 sqrt(ξ ln n / N), n = Summe der abgezinsten Zählungen."""
    n = np.maximum(cnt.sum(axis=-1, keepdims=True), 1.0)
    z = np.maximum(cnt, C.D_UCB_NULL)
    return np.where(cnt > C.D_UCB_NULL, sm / z + 2.0 * np.sqrt(C.XI * np.log(n) / z), np.inf)


def simuliere(v: Verfahren, welt: Welt, seed: int, record: bool = False) -> Ergebnis:
    """T Runden des Verfahrens auf allen Läufen der Welt."""
    T, n, K = welt.theta.shape
    zeilen = np.arange(n)
    lauf = np.arange(n)
    coin_key = R.schluessel(R.MUENZE, lauf, 0)
    ts_key = R.schluessel(R.THOMPSON, lauf[:, None], np.arange(K)[None, :])
    erk_key = R.schluessel(R.ERKUNDEN, lauf, 0)
    arm_key = R.schluessel(R.ERKUNDEN_ARM, lauf, 0)
    art, tau = v.art, v.tau
    gamma = None
    if art in ("d_ucb", "d_ts"):
        gamma = 1.0 if tau is None else 1.0 - 1.0 / tau
    fenster = art in ("sw_ucb", "sw_ts") and tau is not None
    cnt = np.zeros((n, K))
    sm = np.zeros((n, K))
    up = np.zeros((n, K))
    dn = np.zeros((n, K))
    hist_a = np.zeros((T, n), dtype=np.int8) if fenster else None
    hist_r = np.zeros((T, n), dtype=np.int8) if fenster else None
    aktionen = np.zeros((T, n), dtype=np.int8) if record else None
    neustarts = np.zeros(n, dtype=np.int64)
    dyn = np.zeros(n)
    ertrag = np.zeros(n)
    zeiten = pruefzeiten(T)
    kurve = np.empty((len(zeiten), n))
    j = 0
    for t in range(T):
        th = welt.theta[t]
        if fenster and t >= tau + 1:
            a_alt = hist_a[t - tau - 1]
            cnt[zeilen, a_alt] -= 1
            sm[zeilen, a_alt] -= hist_r[t - tau - 1]
        if art == "rs_per" and tau is not None and t > 0 and t % tau == 0:
            cnt[:] = 0
            sm[:] = 0
            neustarts += 1
        if art == "rs_orakel" and welt.wechsel[t].any():
            m = welt.wechsel[t]
            cnt[m] = 0
            sm[m] = 0
            neustarts[m] += 1
        # Auswahl
        if art == "ucb1":
            a = np.argmax(index_ucb1(cnt, sm, t), axis=1)
        elif art == "sw_ucb":
            a = np.argmax(index_sw_ucb(cnt, sm, t, tau), axis=1)
        elif art == "d_ucb":
            a = np.argmax(index_d_ucb(cnt, sm), axis=1)
        else:  # alle Thompson-Varianten
            erfolg = np.maximum(sm, 0.0)
            misserfolg = np.maximum(cnt - sm, 0.0)
            werte = R.beta(1.0 + erfolg, 1.0 + misserfolg, R.uniform(seed, ts_key + t))
            a = np.argmax(werte, axis=1)
            if art == "rs_cusum" and v.erkunden > 0:
                ex = R.uniform(seed, erk_key + t) < v.erkunden
                if ex.any():
                    a = np.where(ex, np.minimum((R.uniform(seed, arm_key + t) * K).astype(np.int64), K - 1), a)
        pa = th[zeilen, a]
        r = (R.uniform(seed, coin_key + t) < pa).astype(float)
        dyn += th.max(axis=1) - pa
        ertrag += pa
        if record:
            aktionen[t] = a
        # Fortschreiben
        if gamma is not None:
            cnt *= gamma
            sm *= gamma
        if art == "rs_cusum":
            na = cnt[zeilen, a]
            ok = na >= C.CUSUM_NMIN
            mittel = np.where(ok, sm[zeilen, a] / np.maximum(na, 1), 0.0)
            x = r - mittel
            neu_up = np.where(ok, np.maximum(0.0, up[zeilen, a] + x - v.delta), 0.0)
            neu_dn = np.where(ok, np.maximum(0.0, dn[zeilen, a] - x - v.delta), 0.0)
            up[zeilen, a] = neu_up
            dn[zeilen, a] = neu_dn
        cnt[zeilen, a] += 1
        sm[zeilen, a] += r
        if fenster:
            hist_a[t] = a
            hist_r[t] = r
        if art == "rs_cusum":
            alarm = (neu_up > v.h) | (neu_dn > v.h)
            if alarm.any():
                cnt[alarm] = 0
                sm[alarm] = 0
                up[alarm] = 0
                dn[alarm] = 0
                neustarts[alarm] += 1
        if t + 1 == zeiten[j]:
            kurve[j] = dyn
            j += 1
    bester_fester = welt.theta.sum(axis=0).max(axis=1)
    return Ergebnis(dyn, bester_fester - ertrag, neustarts, zeiten, kurve, aktionen)
