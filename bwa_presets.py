"""Permalink (Begrenzen), Presets und Zufalls-Seed-Button (Standardmuster aus dem Demo-Portfolio).

Die Regler τ, h, δ und die Zwangserkundung stehen nur da, wenn ein gewähltes Verfahren sie benutzt. Für sie gilt das KEPT-Muster (DEMO-PLAYBOOK §3): Permalink und Preset schreiben den Wert nur in einen
Ablageschlüssel, der Regler liest ihn unmittelbar vor dem Zeichnen (`seed_widget`)."""

import math
import random
from dataclasses import dataclass
from typing import Callable

import streamlit as st

import bwa_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: Callable
    default: object
    lo: float | None = None
    hi: float | None = None


def _naechster(werte):
    """Auf den nächsten erlaubten Wert einrasten (kleinerer Wert bei Gleichstand)."""
    def cast(value):
        x = float(value)
        if not math.isfinite(x):
            raise ValueError(value)
        return min(werte, key=lambda w: (abs(w - x), w))
    return cast


def _raster(lo, hi, schritt):
    def cast(value):
        x = float(value)
        if not math.isfinite(x):
            raise ValueError(value)
        x = min(hi, max(lo, x))
        return int(lo + math.floor((x - lo) / schritt + 0.5) * schritt)
    return cast


def _verfahren_liste(value):
    """Aus der Adresszeile („ts,ucb1“) eine Liste: nur bekannte Namen, keine Wiederholung, höchstens MAX_VERFAHREN, in der Reihenfolge der Auswahlliste."""
    gewaehlt = {s for s in str(value).split(",") if s in C.VERFAHREN}
    return [v for v in C.VERFAHREN if v in gewaehlt][: C.MAX_VERFAHREN]


def _ja_nein(value):
    text = str(value).strip().lower()
    if text in ("1", "true", "ja"):
        return True
    if text in ("0", "false", "nein"):
        return False
    raise ValueError(value)


SETTING_SPECS = {
    "szenario_select": SettingSpec("s", int, C.DEFAULT_SZENARIO, 0, len(C.SZENARIEN) - 1),
    "verfahren_multi": SettingSpec("v", _verfahren_liste, list(C.DEFAULT_VERFAHREN)),
    "tau_slider": SettingSpec("tau", _naechster(C.TAUS), C.DEFAULT_TAU, C.TAUS[0], C.TAUS[-1]),
    "h_slider": SettingSpec("h", _naechster(C.H_WERTE), C.DEFAULT_H, C.H_WERTE[0], C.H_WERTE[-1]),
    "delta_slider": SettingSpec("delta", _naechster(C.DELTA_WERTE), C.DEFAULT_DELTA, C.DELTA_WERTE[0], C.DELTA_WERTE[-1]),
    "erkunden_toggle": SettingSpec("e", _ja_nein, False),
    "runs_slider": SettingSpec("runs", int, C.DEFAULT_RUNS, C.RUNS_MIN, C.RUNS_MAX),
    "t_slider": SettingSpec("t", _raster(C.T_MIN, C.T_MAX, C.T_SCHRITT), C.DEFAULT_T, C.T_MIN, C.T_MAX),
    "seed_input": SettingSpec("seed", int, C.DEFAULT_SEED, 0, C.SEED_MAX),
}
PRESET_KEYS = {"szenario": "szenario_select", "verfahren": "verfahren_multi", "tau": "tau_slider", "h": "h_slider", "delta": "delta_slider",
               "erkunden": "erkunden_toggle", "runs": "runs_slider", "t": "t_slider", "seed": "seed_input"}
# Regler, die je nach Verfahrensauswahl ausgeblendet sind: der zuletzt gewählte Wert bleibt in KEPT erhalten
KEPT = {key: f"_kept_{key}" for key in ("tau_slider", "h_slider", "delta_slider", "erkunden_toggle")}


def _standard(state_key):
    wert = SETTING_SPECS[state_key].default
    return list(wert) if isinstance(wert, (list, tuple)) else wert


def wert(state_key):
    """Aktueller Wert eines Reglers, auch wenn er gerade ausgeblendet ist."""
    if state_key in st.session_state:
        return st.session_state[state_key]
    if state_key in KEPT and KEPT[state_key] in st.session_state:
        return st.session_state[KEPT[state_key]]
    return _standard(state_key)


def init_session_state_defaults():
    for state_key in SETTING_SPECS:
        if state_key not in KEPT and state_key not in st.session_state:
            st.session_state[state_key] = _standard(state_key)


def seed_widget(state_key):
    """Vor dem Zeichnen eines ausblendbaren Reglers: fehlt sein Zustand, kommt der zuletzt gewählte (oder der Standard-)Wert."""
    if state_key not in st.session_state:
        st.session_state[state_key] = st.session_state.get(KEPT[state_key], _standard(state_key))


def merke(state_key, value):
    st.session_state[KEPT[state_key]] = value


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf die Reglergrenzen begrenzt."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                value = spec.caster(qp[spec.url_param])
            except (ValueError, TypeError):
                continue
            if spec.lo is not None:
                value = max(spec.lo, value)
            if spec.hi is not None:
                value = min(spec.hi, value)
            st.session_state[KEPT.get(state_key, state_key)] = value
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            if isinstance(value, (list, tuple)):
                value = ",".join(value)
            elif isinstance(value, bool):
                value = int(value)
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    """Setzt JEDEN Regler (auch ausgeblendete, dort über KEPT)."""
    for key, state_key in PRESET_KEYS.items():
        value = C.PRESETS[name][key]
        value = list(value) if isinstance(value, tuple) else value
        if state_key in KEPT:
            st.session_state[KEPT[state_key]] = value
            st.session_state.pop(state_key, None)
        else:
            st.session_state[state_key] = value


def _gleich(a, b) -> bool:
    if isinstance(a, (list, tuple)):
        return sorted(a) == sorted(b)
    return a == b


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None (zustandslos, über alle Regler aus SETTING_SPECS)."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(_gleich(wert(state_key), preset[preset_key_of[state_key]]) for state_key in SETTING_SPECS):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["seed_input"] = random.randint(0, C.SEED_MAX)
