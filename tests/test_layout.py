"""Layout (DEMO-PLAYBOOK §2): fester Kopf, Schnellstart oben in der Seitenleiste, aktives Preset hervorgehoben, ausblendbare Regler behalten ihren Wert."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import bwa_constants as C
import bwa_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")
pytestmark = pytest.mark.usefixtures("kleine_rechnung")     # Bedienung und Darstellung, keine Zahlen (siehe conftest.py)
REGLER_ARTEN = ("slider", "number_input", "select_slider", "selectbox", "multiselect", "radio", "toggle", "checkbox", "text_input")


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _typen(at) -> dict:
    return {b.label: b.proto.type for b in at.sidebar.button if b.label in C.PRESETS}


def _regler(at, key):
    for art in REGLER_ARTEN:
        try:
            return getattr(at.sidebar, art)(key=key)
        except KeyError:
            continue
    raise AssertionError(f"Regler {key} steht nicht in der Seitenleiste")


def _anderer_wert(key, regler):
    spec = P.SETTING_SPECS[key]
    if key == "verfahren_multi":
        return ["ucb1", "d_ucb", "rs_cusum"]
    if key == "erkunden_toggle":
        return not regler.value
    return spec.hi if regler.value != spec.hi else spec.lo


def test_presets_stehen_in_der_seitenleiste_und_nicht_im_hauptbereich():
    at = _app()
    assert [b.label for b in at.sidebar.button][: len(C.PRESETS)] == list(C.PRESETS)
    assert not [b for b in at.main.button if b.label in C.PRESETS]


def test_titel_steht_im_festen_kopf():
    at = _app()
    assert "st-key-kopf" in " ".join(h.proto.body for h in at.get("html"))
    assert at.title[0].value


def test_beim_start_ist_genau_das_erste_preset_hervorgehoben():
    typen = _typen(_app())
    assert [name for name, typ in typen.items() if typ == "primary"] == [next(iter(C.PRESETS))]


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_angeklicktes_preset_ist_hervorgehoben_und_bleibt_es(name):
    at = _app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert [n for n, typ in _typen(at).items() if typ == "primary"] == [name]
    at.run()
    assert [n for n, typ in _typen(at).items() if typ == "primary"] == [name]
    assert not at.exception


def test_jeder_regler_der_seitenleiste_steht_in_setting_specs():
    at = _app()
    schluessel = {w.key for art in REGLER_ARTEN for w in getattr(at.sidebar, art) if w.key}
    fehlt = schluessel - set(P.SETTING_SPECS)
    assert not fehlt, f"Regler {sorted(fehlt)} fehlen in SETTING_SPECS"
    assert set(P.SETTING_SPECS) <= schluessel, "beim Start stehen alle Regler da (alle Regler-Verfahren sind gewählt)"


@pytest.mark.parametrize("state_key", list(P.SETTING_SPECS))
def test_jede_aenderung_eines_reglers_hebt_die_hervorhebung_auf(state_key):
    at = _app()
    regler = _regler(at, state_key)
    regler.set_value(_anderer_wert(state_key, regler)).run()
    assert not at.exception
    assert "primary" not in _typen(at).values()
    name = next(iter(C.PRESETS))
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert _typen(at)[name] == "primary"


def test_ausgeblendete_regler_erscheinen_nur_bei_passendem_verfahren_und_behalten_ihren_wert():
    at = _app()
    at.sidebar.select_slider(key="tau_slider").set_value(400).run()
    at.sidebar.multiselect(key="verfahren_multi").set_value(["ts", "ucb1"]).run()
    assert not at.exception
    assert not [w for w in at.sidebar.select_slider if w.key in ("tau_slider", "h_slider", "delta_slider")]
    assert not [w for w in at.sidebar.toggle]
    at.sidebar.multiselect(key="verfahren_multi").set_value(["ts", "sw_ts"]).run()
    assert at.sidebar.select_slider(key="tau_slider").value == 400


def test_permalink_setzt_die_regler():
    at = AppTest.from_file(APP, default_timeout=300)
    for k, v in {"s": "2", "v": "ts,sw_ts", "tau": "250", "runs": "7", "t": "2000", "seed": "11"}.items():
        at.query_params[k] = v
    at.run()
    assert not at.exception
    assert at.sidebar.selectbox(key="szenario_select").value == 2
    assert at.sidebar.multiselect(key="verfahren_multi").value == ["ts", "sw_ts"]
    assert at.sidebar.select_slider(key="tau_slider").value == 250
    assert at.sidebar.slider(key="runs_slider").value == 7 and at.sidebar.slider(key="t_slider").value == 2000
    assert at.sidebar.number_input(key="seed_input").value == 11
