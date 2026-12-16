"""Die Welt: K Ladestationen, deren Erfolgswahrscheinlichkeit sich mit der Runde ändert. Für jeden Lauf ein eigener Pfad, alle Läufe als Array (Zeit, Lauf, Station).

Szenarien (bwa_constants.SZENARIEN):
  sprung_U     U Sprünge je Lauf zu gleichverteilt zufälligen Zeitpunkten; bei jedem Sprung werden alle Raten neu gezogen (gleiche Regel wie zu Beginn), die neue beste Station ist immer eine andere.
  drift_s      jede Rate macht je Runde einen Irrfahrt-Schritt N(0, s²), an 0,05 und 0,95 reflektiert.
  nachbau      Simulationsbeispiel von Garivier und Moulines nach dem Text: K = 3, Raten 0,5 / 0,3 / 0,4; Station 3 steht zwischen 0,3 T und 0,5 T auf 0,9 (bei T = 10 000: Runde 3000 bis 4999).
  verdeckt     ein Sprung zu einer zufälligen Zeit in [0,2 T; 0,6 T): eine andere Station steigt auf den bisher besten Wert + 0,2, alle anderen bleiben (auch die alte beste).
  sichtbar     derselbe Zeitpunkt und dieselbe Station, aber sie tauscht den Wert mit der alten besten: die bisher gespielte Station fällt.
Regret gegen die beste Station je Runde (dynamisch) und gegen die beste feste Station (statisch) siehe bwa_lauf.py."""

from dataclasses import dataclass

import numpy as np

import bwa_constants as C
import bwa_rng as R


@dataclass(frozen=True)
class Welt:
    theta: np.ndarray    # (T, Läufe, K) Erfolgswahrscheinlichkeit je Runde
    wechsel: np.ndarray  # (T, Läufe) bool: in dieser Runde ist ein Sprung (nur Sprung-Szenarien, Nachbau, verdeckt, sichtbar)
    sprungwelt: bool     # True, wenn die Sprungzeiten feststehen (für den Orakel-Neustart); bei Drift False

    @property
    def T(self):
        return self.theta.shape[0]

    @property
    def laeufe(self):
        return self.theta.shape[1]

    @property
    def K(self):
        return self.theta.shape[2]


def ziehe_stationen(seed: int, laeufe: np.ndarray, nummer: np.ndarray, vorher: np.ndarray | None = None, K: int = C.K):
    """Je Eintrag eine Instanz (Raten (n, K), beste Station (n,)): die übrigen Stationen um BASIS gestreut, die beste genau ABSTAND über dem Maximum der übrigen.
    `nummer` unterscheidet die Ziehungen eines Laufs (0 = Start, j = j-ter Sprung); mit `vorher` ist die neue beste Station immer eine andere."""
    laeufe = np.asarray(laeufe)
    nummer = np.asarray(nummer, dtype=np.int64)
    arme = np.arange(K)
    u = R.uniform(seed, R.schluessel(R.WELT, laeufe[:, None], arme[None, :]) + nummer[:, None])
    theta = np.clip(C.BASIS + C.STREUUNG * R.normal(u), C.KLEMME_LO, C.KLEMME_HI)
    w = R.uniform(seed, R.schluessel(R.WELT, laeufe, K) + nummer)
    if vorher is None:
        beste = np.minimum((w * K).astype(np.int64), K - 1)
    else:
        beste = (np.asarray(vorher) + 1 + np.minimum((w * (K - 1)).astype(np.int64), K - 2)) % K
    reihen = np.arange(len(laeufe))
    rest = theta.copy()
    rest[reihen, beste] = -1.0
    theta[reihen, beste] = np.clip(rest.max(axis=1) + C.ABSTAND, C.KLEMME_LO, C.KLEMME_HI)
    return theta, beste


def sprungzeiten(seed: int, T: int, laeufe: int, U: int) -> np.ndarray:
    """(Läufe, U) verschiedene Runden aus 1 .. T-1, aufsteigend. Die Mengen für verschiedene U sind ineinander geschachtelt (U kleinste von T-1 Gleichverteilten)."""
    if U <= 0:
        return np.zeros((laeufe, 0), dtype=np.int64)
    u = R.uniform(seed, R.schluessel(R.SPRUNGZEIT, np.arange(laeufe)[:, None], 0) + np.arange(1, T)[None, :])
    kleinste = np.argsort(u, axis=1, kind="stable")[:, : min(U, T - 1)]
    return np.sort(kleinste + 1, axis=1)


def _sprung(seed: int, T: int, laeufe: int, U: int) -> Welt:
    idx = np.arange(laeufe)
    theta0, beste = ziehe_stationen(seed, idx, np.zeros(laeufe, dtype=np.int64))
    zeiten = sprungzeiten(seed, T, laeufe, U)
    THETA = np.empty((T, laeufe, C.K))
    W = np.zeros((T, laeufe), dtype=bool)
    stand, start = theta0, 0
    naechster = np.zeros(laeufe, dtype=np.int64)
    U = zeiten.shape[1]
    for t in range(T):
        if U > 0:
            trifft = (naechster < U) & (zeiten[idx, np.minimum(naechster, U - 1)] == t)
            if trifft.any():
                THETA[start:t] = stand
                start = t
                welche = idx[trifft]
                neu, nb = ziehe_stationen(seed, welche, naechster[trifft] + 1, vorher=beste[trifft])
                stand = stand.copy()
                stand[trifft] = neu
                beste = beste.copy()
                beste[trifft] = nb
                W[t] = trifft
                naechster[trifft] += 1
    THETA[start:T] = stand
    return Welt(THETA, W, True)


def reflektiere(x: np.ndarray) -> np.ndarray:
    x = np.where(x < C.DRIFT_LO, 2 * C.DRIFT_LO - x, x)
    x = np.where(x > C.DRIFT_HI, 2 * C.DRIFT_HI - x, x)
    return np.clip(x, C.DRIFT_LO, C.DRIFT_HI)


def _drift(seed: int, T: int, laeufe: int, sigma: float) -> Welt:
    idx = np.arange(laeufe)
    stand, _ = ziehe_stationen(seed, idx, np.zeros(laeufe, dtype=np.int64))
    THETA = np.empty((T, laeufe, C.K))
    basis = R.schluessel(R.DRIFT, idx[:, None], np.arange(C.K)[None, :])
    for t in range(T):
        THETA[t] = stand
        stand = reflektiere(stand + sigma * R.normal(R.uniform(seed, basis + t)))
    return Welt(THETA, np.zeros((T, laeufe), dtype=bool), False)


def _nachbau(T: int, laeufe: int) -> Welt:
    THETA = np.empty((T, laeufe, 3))
    THETA[:] = np.array([0.5, 0.3, 0.4])
    a, b = (3 * T) // 10, (5 * T) // 10
    THETA[a:b, :, 2] = 0.9
    W = np.zeros((T, laeufe), dtype=bool)
    W[a] = True
    W[b] = True
    return Welt(THETA, W, True)


def versuch_wahl(seed: int, T: int, laeufe: int):
    """Sprungzeit je Lauf (in [0,2 T; 0,6 T)) und die Station, die besser wird (eine andere als die beste)."""
    idx = np.arange(laeufe)
    theta, beste = ziehe_stationen(seed, idx, np.zeros(laeufe, dtype=np.int64))
    u_t = R.uniform(seed, R.schluessel(R.VERSUCH, idx, 0))
    u_j = R.uniform(seed, R.schluessel(R.VERSUCH, idx, 1))
    zeit = (T // 5) + np.minimum((u_t * ((2 * T) // 5)).astype(np.int64), (2 * T) // 5 - 1)
    j = (beste + 1 + np.minimum((u_j * (C.K - 1)).astype(np.int64), C.K - 2)) % C.K
    return theta, beste, zeit, j


def _versuch(seed: int, T: int, laeufe: int, art: str) -> Welt:
    theta, beste, zeit, j = versuch_wahl(seed, T, laeufe)
    idx = np.arange(laeufe)
    nach = theta.copy()
    if art == "verdeckt":
        nach[idx, j] = np.clip(theta[idx, beste] + C.ABSTAND, C.KLEMME_LO, C.KLEMME_HI)
    else:
        nach[idx, j] = theta[idx, beste]
        nach[idx, beste] = theta[idx, j]
    THETA = np.empty((T, laeufe, C.K))
    W = np.zeros((T, laeufe), dtype=bool)
    for r in range(laeufe):
        THETA[: zeit[r], r] = theta[r]
        THETA[zeit[r]:, r] = nach[r]
        W[zeit[r], r] = True
    return Welt(THETA, W, True)


def baue_welt(szenario: str, T: int, laeufe: int, seed: int) -> Welt:
    """Die Welt eines Szenarios. Die Läufe sind unabhängig von `laeufe` (die ersten k Läufe eines großen Aufrufs gleichen einem Aufruf mit k Läufen)."""
    if szenario.startswith("sprung_"):
        return _sprung(seed, T, laeufe, int(szenario.split("_")[1]))
    if szenario.startswith("drift_"):
        return _drift(seed, T, laeufe, float(szenario.split("_")[1]))
    if szenario == "nachbau":
        return _nachbau(T, laeufe)
    if szenario in ("verdeckt", "sichtbar"):
        return _versuch(seed, T, laeufe, szenario)
    raise ValueError(szenario)


def wechsel_der_besten(welt: Welt) -> np.ndarray:
    """Je Lauf: wie oft die beste Station von einer Runde zur nächsten wechselt."""
    am = welt.theta.argmax(axis=2)
    return (am[1:] != am[:-1]).sum(axis=0)
