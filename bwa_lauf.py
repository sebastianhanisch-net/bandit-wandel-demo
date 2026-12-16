"""Ein Lauf der App: aus den Reglern die Verfahren bauen, rechnen und zusammenfassen (Mittel, Standardfehler, gepaarte Differenz)."""

from dataclasses import dataclass

import numpy as np

import bwa_constants as C
import bwa_verfahren as V


@dataclass(frozen=True)
class Einstellungen:
    szenario: str = C.SZENARIEN[C.DEFAULT_SZENARIO]
    verfahren: tuple = C.DEFAULT_VERFAHREN
    tau: int = C.DEFAULT_TAU
    h: int = C.DEFAULT_H
    delta: float = C.DEFAULT_DELTA
    erkunden: bool = False
    runs: int = C.DEFAULT_RUNS
    T: int = C.DEFAULT_T
    seed: int = C.DEFAULT_SEED


def baue(name: str, tau: int = C.DEFAULT_TAU, h: float = C.DEFAULT_H, delta: float = C.DEFAULT_DELTA, erkunden: bool = False) -> V.Verfahren:
    """Verfahren aus dem Namen der Auswahlliste (bwa_constants.VERFAHREN) und den Reglern."""
    if name == "sw_ucb_inf":
        return V.Verfahren("sw_ucb", tau=None)
    if name in C.TAU_VERFAHREN:
        return V.Verfahren(name, tau=int(tau))
    if name == "rs_cusum":
        return V.Verfahren(name, h=float(h), delta=float(delta), erkunden=C.ERKUNDUNG if erkunden else 0.0)
    return V.Verfahren(name)


def anwendbar(name: str, sprungwelt: bool) -> bool:
    """Der Orakel-Neustart braucht feste Sprungzeiten; bei Drift gibt es keine."""
    return name != "rs_orakel" or sprungwelt


def beschriftung(name: str, e: "Einstellungen") -> str:
    basis = C.VERFAHREN_NAMEN[name]
    if name in C.TAU_VERFAHREN:
        return f"{basis}, τ = {e.tau}"
    if name == "rs_cusum":
        return f"{basis}, h = {e.h}, δ = {zahl(e.delta, 2)}" + (", 2 % Erkundung" if e.erkunden else "")
    return basis


def zahl(x: float, stellen: int = 0) -> str:
    """Deutsche Zahl mit Dezimalkomma und geschütztem Tausenderabstand."""
    text = f"{x:,.{stellen}f}"
    return text.replace(",", "_").replace(".", ",").replace("_", " ")


def mittel_se(x) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    se = float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0
    return float(x.mean()), se


def gepaart(a, b) -> tuple[float, float]:
    """Mittel und Standardfehler der Differenz a - b je Lauf (gleiche Welt, gleiche Münzen)."""
    return mittel_se(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))


def abstand_in_se(differenz: float, se: float) -> float:
    """Differenz in Standardfehlern; 0 bei gleichen Werten, unendlich bei Differenz ohne Streuung."""
    if se > 0:
        return differenz / se
    return 0.0 if differenz == 0 else float(np.sign(differenz) * np.inf)


def rangfolge(ergebnisse: dict) -> list:
    """Verfahrensnamen nach mittlerem dynamischen Regret (kleinstes zuerst); bei gleichem Mittel zählt die Reihenfolge der Auswahlliste."""
    return sorted(ergebnisse, key=lambda k: (round(float(np.mean(ergebnisse[k].dyn)), 9), C.VERFAHREN.index(k)))
