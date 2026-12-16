"""Die vorgerechnete Tabelle (100 Läufe, T = 10 000, Zufalls-Seed 2026) und ihre Auswertung: bestes τ, beste Verfahren je Szenario, Abstände in Standardfehlern, Robustheit gegen τ."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

import bwa_constants as C
import bwa_lauf as L
import bwa_verfahren as V

FAMILIEN = ("sw_ucb", "d_ucb", "sw_ts", "d_ts", "rs_per")
FAMILIEN_UCB = ("sw_ucb", "d_ucb")
UNBEGRENZT = "inf"


def bem9_tau(T: int, U: int) -> int:
    """Fensterlänge nach Bemerkung 9 (Garivier und Moulines, B = 1): τ = 2 sqrt(T ln T / Υ); braucht T und die Zahl der Sprünge Υ."""
    return int(round(2.0 * np.sqrt(T * np.log(T) / U)))


def ist_sprungwelt(szenario: str) -> bool:
    return not szenario.startswith("drift_")


def schluessel_der_tabelle(szenario: str) -> list:
    k = ["ts", "ucb1", "sw_ucb:inf", "d_ucb:inf"]
    k += [f"{fam}:{tau}" for fam in FAMILIEN for tau in C.TAUS]
    k += [f"rs_cusum:h{h}:d0.1:e{e}" for h in C.H_WERTE for e in ("0", "0.02")]
    k += [f"rs_cusum:h8:d{d}:e0" for d in C.DELTA_WERTE if d != 0.1]
    if ist_sprungwelt(szenario):
        k.append("rs_orakel")
    if szenario.startswith("sprung_") and szenario != "sprung_0":
        k.append("sw_ucb_bem9")
    return k


def zellen_der_gegenprobe() -> list:
    """[(Szenario, Schlüssel)], die je Seed aus C.GEGEN_SEEDS gerechnet werden: nur die Zellen, von denen eine Aussage in App oder README abhängt (τ-Regel und Drift-Vergleich von CUSUM)."""
    zellen = [("drift_0.01", "d_ts:400"), ("drift_0.01", "d_ts:2500"), ("drift_0.03", "d_ts:120"), ("drift_0.03", "d_ts:2500")]
    zellen += [("sprung_0", "ts")] + [("sprung_0", f"{fam}:{tau}") for fam in FAMILIEN_UCB for tau in C.TAUS]
    zellen += [(s, k) for s in ("drift_0.001", "drift_0.003", "drift_0.01", "drift_0.03") for k in ("ts", "ucb1", "sw_ucb:inf", "d_ucb:inf", "rs_cusum:h8:d0.1:e0")]
    return zellen


def verfahren_zu(schluessel: str, szenario: str) -> V.Verfahren:
    art, *par = schluessel.split(":")
    if art in FAMILIEN:
        return V.Verfahren(art, tau=None if par[0] == UNBEGRENZT else int(par[0]))
    if art == "rs_cusum":
        return V.Verfahren(art, h=float(par[0][1:]), delta=float(par[1][1:]), erkunden=float(par[2][1:]))
    if art == "sw_ucb_bem9":
        return V.Verfahren("sw_ucb", tau=bem9_tau(C.TABELLE_T, int(szenario.split("_")[1])))
    return V.Verfahren(art)


@lru_cache(maxsize=1)
def lade() -> dict:
    return json.loads((Path(__file__).resolve().parent / C.TABELLE_DATEI).read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def dyn(szenario: str, schluessel: str) -> np.ndarray:
    a = np.array(lade()["szenarien"][szenario][schluessel]["dyn"])
    a.setflags(write=False)
    return a


def mittel(szenario: str, schluessel: str) -> float:
    return float(dyn(szenario, schluessel).mean())


def se(szenario: str, schluessel: str) -> float:
    return L.mittel_se(dyn(szenario, schluessel))[1]


def fest(szenario: str, schluessel: str) -> float:
    return lade()["szenarien"][szenario][schluessel]["fest"]


def neustarts(szenario: str, schluessel: str) -> float:
    return lade()["szenarien"][szenario][schluessel]["neustarts"]


def vergleich(szenario: str, a: str, b: str) -> tuple[float, float]:
    """Gepaarte Differenz a - b je Lauf: (Mittel, Zahl der Standardfehler). Positiv heißt: b hat weniger Regret."""
    m, s = L.gepaart(dyn(szenario, a), dyn(szenario, b))
    return m, L.abstand_in_se(m, s)


def bestes_tau(szenario: str, fam: str) -> tuple[int, float]:
    """Bestes τ der Familie auf dem Gitter (ohne τ = ∞) und sein mittlerer Regret; bei Gleichstand das kleinste τ."""
    werte = [(mittel(szenario, f"{fam}:{t}"), t) for t in C.TAUS]
    m, t = min(werte)
    return t, m


def bester_detektor(szenario: str) -> str:
    """Bester CUSUM-Neustart mit δ = 0,1 über h und Zwangserkundung (nachträglich je Szenario gewählt)."""
    return min((f"rs_cusum:h{h}:d0.1:e{e}" for h in C.H_WERTE for e in ("0", "0.02")), key=lambda k: mittel(szenario, k))


def stationaere(szenario: str) -> list:
    """Verfahren ohne Vergessen: Thompson, UCB1 und die beiden Kontrollen mit der Weite von SW-/D-UCB."""
    return ["ts", "ucb1", "sw_ucb:inf", "d_ucb:inf"]


def vergessende(szenario: str) -> list:
    """Alle Fenster-, Abzinsungs- und Neustartverfahren des Gitters (ohne Orakel und ohne die τ = ∞-Kontrollen)."""
    k = [f"{fam}:{t}" for fam in FAMILIEN for t in C.TAUS]
    k += [f"rs_cusum:h{h}:d0.1:e{e}" for h in C.H_WERTE for e in ("0", "0.02")]
    return k


def bestes(szenario: str, kandidaten: list) -> str:
    return min(kandidaten, key=lambda k: (mittel(szenario, k), k))


def fensterfamilien() -> list:
    return [f"{fam}:{t}" for fam in ("sw_ucb", "d_ucb", "sw_ts", "d_ts") for t in C.TAUS]


def karte_zeile(szenario: str) -> dict:
    """Eine Zeile der Karte „Wer gewinnt wann“. CUSUM mit der Voreinstellung h = 8, δ = 0,1 ohne Zwangserkundung."""
    cus = f"rs_cusum:h{C.DEFAULT_H}:d0.1:e0"
    fenster = bestes(szenario, fensterfamilien())
    stat = bestes(szenario, stationaere(szenario))
    kand = [stat, fenster, cus]
    sieger = bestes(szenario, kand)
    zweiter = bestes(szenario, [k for k in kand if k != sieger])
    d, in_se = vergleich(szenario, zweiter, sieger)
    return {
        "szenario": szenario, "ts": "ts", "ucb1": "ucb1", "kontrolle": "sw_ucb:inf", "cusum": cus, "fenster": fenster, "stationaer": stat,
        "sieger": sieger, "zweiter": zweiter, "differenz": d, "in_se": in_se, "orakel": "rs_orakel" if ist_sprungwelt(szenario) else None,
    }


def verhaeltnis_zum_besten_tau(fam: str, tau: int, szenario: str) -> float:
    return mittel(szenario, f"{fam}:{tau}") / bestes_tau(szenario, fam)[1]


def robustheit(fam: str, tau: int) -> dict:
    """Die Regel für „τ0 ist robust“: (a) in mindestens ROBUST_MINDESTENS der nichtstationären Szenarien höchstens ROBUST_FAKTOR × bestes τ der Familie, (b) ohne Wandel höchstens ROBUST_STATIONAER × stationäres Thompson."""
    ok = sum(1 for s in C.ROBUSTHEIT_SZENARIEN if verhaeltnis_zum_besten_tau(fam, tau, s) <= C.ROBUST_FAKTOR)
    stationaer = mittel("sprung_0", f"{fam}:{tau}") / mittel("sprung_0", "ts")
    groesste = max(verhaeltnis_zum_besten_tau(fam, tau, s) for s in C.ROBUSTHEIT_SZENARIEN)
    return {"szenarien_ok": ok, "von": len(C.ROBUSTHEIT_SZENARIEN), "stationaer_zu_ts": stationaer, "groesste": groesste,
            "klausel1": ok >= C.ROBUST_MINDESTENS, "klausel2": stationaer <= C.ROBUST_STATIONAER}


def sweep(szenario: str, fam: str) -> list:
    """[(τ, Mittel, Standardfehler)] auf dem Gitter; am Ende τ = None für „ohne Vergessen“ (bei UCB die Kontrolle, bei Thompson stationäres Thompson)."""
    z = [(t, mittel(szenario, f"{fam}:{t}"), se(szenario, f"{fam}:{t}")) for t in C.TAUS]
    if fam in FAMILIEN_UCB:
        z.append((None, mittel(szenario, f"{fam}:inf"), se(szenario, f"{fam}:inf")))
    else:
        z.append((None, mittel(szenario, "ts"), se(szenario, "ts")))
    return z


def delta_sweep(szenario: str) -> list:
    return [(d, mittel(szenario, f"rs_cusum:h8:d{d}:e0"), se(szenario, f"rs_cusum:h8:d{d}:e0")) for d in C.DELTA_WERTE]


def name_zu(schluessel: str, kurz: bool = False) -> str:
    """Lesbarer Name einer Tabellenzelle."""
    art, *par = schluessel.split(":")
    if art in ("sw_ucb", "d_ucb") and par and par[0] == UNBEGRENZT:
        return {"sw_ucb": "SW-UCB ohne Vergessen", "d_ucb": "D-UCB ohne Vergessen"}[art]
    kurznamen = {"ts": "Thompson", "ucb1": "UCB1", "sw_ucb": "SW-UCB", "d_ucb": "D-UCB", "sw_ts": "SW-Thompson", "d_ts": "D-Thompson",
                 "rs_per": "Neustart alle τ", "rs_cusum": "CUSUM-Neustart", "rs_orakel": "Orakel-Neustart", "sw_ucb_bem9": "SW-UCB nach Bem. 9"}
    n = kurznamen[art]
    if art in FAMILIEN:
        return f"{n} (τ = {par[0]})"
    if art == "rs_cusum":
        extra = ", 2 % Erkundung" if par[2] != "e0" else ""
        return n if kurz else f"{n} (h = {par[0][1:]}, δ = {L.zahl(float(par[1][1:]), 2)}{extra})"
    return n
