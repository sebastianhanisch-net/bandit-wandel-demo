"""Presets, Permalink (Begrenzen, Einrasten) und das KEPT-Muster der ausblendbaren Regler."""

import pytest
from streamlit.testing.v1 import AppTest

import bwa_constants as C
import bwa_presets as P


def test_jedes_preset_setzt_jeden_regler_in_den_grenzen():
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert name in C.PRESET_HELP
        assert 0 <= preset["szenario"] < len(C.SZENARIEN)
        assert set(preset["verfahren"]) <= set(C.VERFAHREN) and 1 <= len(preset["verfahren"]) <= C.MAX_VERFAHREN
        assert preset["tau"] in C.TAUS and preset["h"] in C.H_WERTE and preset["delta"] in C.DELTA_WERTE
        assert C.RUNS_MIN <= preset["runs"] <= C.RUNS_MAX and C.T_MIN <= preset["t"] <= C.T_MAX and 0 <= preset["seed"] <= C.SEED_MAX


def test_die_presets_sind_verschieden():
    werte = [tuple(sorted((k, str(v)) for k, v in p.items())) for p in C.PRESETS.values()]
    assert len(set(werte)) == len(werte)


@pytest.mark.parametrize("roh,soll", [("1214", 1214), ("1000", 800), ("1", 30), ("999999", 5000), ("62", 60)])
def test_tau_rastet_auf_das_gitter_ein(roh, soll):
    assert P.SETTING_SPECS["tau_slider"].caster(roh) == soll


def test_verfahrensliste_aus_der_adresszeile():
    cast = P.SETTING_SPECS["verfahren_multi"].caster
    assert cast("sw_ts,ts,quatsch,ts") == ["ts", "sw_ts"]
    assert len(cast(",".join(C.VERFAHREN))) == C.MAX_VERFAHREN
    assert cast("") == []


def test_t_rastet_auf_500er_schritte_ein():
    cast = P.SETTING_SPECS["t_slider"].caster
    assert cast("1000") == 1000 and cast("1740") == 1500 and cast("1760") == 2000 and cast("999999") == 10000 and cast("1") == 1000


def test_unsinnige_werte_werden_abgelehnt():
    for key in ("tau_slider", "h_slider", "delta_slider", "t_slider"):
        for roh in ("abc", "nan", "inf"):
            with pytest.raises(ValueError):
                P.SETTING_SPECS[key].caster(roh)
    with pytest.raises(ValueError):
        P.SETTING_SPECS["erkunden_toggle"].caster("vielleicht")


def _lade(erg):
    import streamlit as st

    import bwa_presets as P

    P.load_permalink_settings()
    st.session_state["stale"] = sorted(k for k in P.KEPT if k in st.session_state)
    st.session_state["kept"] = sorted(v for v in P.KEPT.values() if v in st.session_state)
    for k in P.KEPT:
        P.seed_widget(k)
    st.session_state["geseedet"] = [st.session_state[k] == st.session_state[v] for k, v in P.KEPT.items()]


def test_permalink_legt_ausblendbare_regler_nur_in_kept_ab():
    at = AppTest.from_function(_lade, args=(None,))
    at.query_params["tau"] = "400"
    at.query_params["h"] = "16"
    at.query_params["delta"] = "0.05"
    at.query_params["e"] = "1"
    at.run()
    assert not at.exception
    assert at.session_state["stale"] == []
    assert at.session_state["kept"] == sorted(P.KEPT.values())
    assert all(at.session_state["geseedet"])
    assert at.session_state["tau_slider"] == 400 and at.session_state["erkunden_toggle"] is True


def _preset(name):
    import streamlit as st

    import bwa_presets as P

    P.apply_preset(name)
    st.session_state["stale"] = sorted(k for k in P.KEPT if k in st.session_state)
    for k in P.KEPT:
        P.seed_widget(k)
    st.session_state["geseedet"] = [st.session_state[k] == st.session_state[v] for k, v in P.KEPT.items()]


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_preset_legt_ausblendbare_regler_nur_in_kept_ab(name):
    at = AppTest.from_function(_preset, args=(name,))
    at.run()
    assert not at.exception
    assert at.session_state["stale"] == []
    assert all(at.session_state["geseedet"])
