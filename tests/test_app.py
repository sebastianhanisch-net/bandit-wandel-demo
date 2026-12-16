"""End-to-end Smoke-Test über Streamlits AppTest: Standard, jeder Button, jeder Regler an Minimum und Maximum, jedes Szenario, jedes Verfahren, leere Auswahl, teuerster Randfall."""

import os
import time

import pytest
from streamlit.testing.v1 import AppTest

import bwa_constants as C

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "600"))
TEUER = ["ts", "sw_ts", "d_ts", "rs_per", "rs_cusum", "rs_orakel"]     # sechs Verfahren, alle mit Beta-Ziehungen: der teuerste Fall


klein = pytest.mark.usefixtures("kleine_rechnung")   # siehe conftest.py


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_die_seite_zeigt_alle_abschnitte_und_verdikte():
    at = _fresh_app()
    assert any(m.value.startswith("## 1️⃣ Die Welt und die Verfahren") for m in at.markdown)
    koepfe = [s.value for s in at.subheader]
    for titel in ("🔬 Gedächtnislänge: Welches τ?", "🧭 Wer gewinnt wann?", "🔍 Sichtbarer oder verdeckter Wandel", "🚧 Wo die Annahmen enden"):
        assert titel in koepfe
    assert len(at.metric) == 4
    assert len(at.success) + len(at.info) + len(at.warning) >= 4
    assert len(at.dataframe) == 4


@klein
def test_jeder_button_laeuft_durch():
    labels = [b.label for b in _fresh_app().button]
    assert labels
    for index, label in enumerate(labels):
        at = _fresh_app()
        at.button[index].click().run(timeout=TIMEOUT)
        assert not at.exception, (label, [str(e) for e in at.exception])


@klein
@pytest.mark.parametrize("key", ["runs_slider", "t_slider"])
@pytest.mark.parametrize("kante", ["min", "max"])
def test_schieberegler_an_den_grenzen(key, kante):
    at = _fresh_app()
    s = at.sidebar.slider(key=key)
    s.set_value(int(s.min if kante == "min" else s.max)).run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]


@klein
@pytest.mark.parametrize("key,werte", [("tau_slider", C.TAUS), ("h_slider", C.H_WERTE), ("delta_slider", C.DELTA_WERTE)])
@pytest.mark.parametrize("kante", [0, -1])
def test_stufenregler_an_den_grenzen(key, werte, kante):
    at = _fresh_app()
    at.sidebar.select_slider(key=key).set_value(werte[kante]).run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]


@klein
@pytest.mark.parametrize("index", range(len(C.SZENARIEN)))
def test_jedes_szenario(index):
    at = _fresh_app()
    at.sidebar.multiselect(key="verfahren_multi").set_value(["ts", "rs_orakel"])
    at.sidebar.selectbox(key="szenario_select").set_value(index).run(timeout=TIMEOUT)
    assert not at.exception, (C.SZENARIEN[index], [str(e) for e in at.exception])
    hinweis = any("Orakel-Neustart wird ausgelassen" in c.value for c in at.caption)
    assert hinweis == C.SZENARIEN[index].startswith("drift_")


@klein
@pytest.mark.parametrize("verfahren", C.VERFAHREN)
def test_jedes_verfahren_einzeln(verfahren):
    at = _fresh_app()
    at.sidebar.multiselect(key="verfahren_multi").set_value([verfahren]).run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    assert any("Nur ein Verfahren" in m.value for m in at.info)


@klein
def test_leere_auswahl():
    at = _fresh_app()
    at.sidebar.multiselect(key="verfahren_multi").set_value([]).run(timeout=TIMEOUT)
    assert not at.exception
    assert any("mindestens ein Verfahren" in m.value for m in at.info)


@klein
def test_nur_orakel_bei_drift_bleibt_ohne_verfahren():
    at = _fresh_app()
    at.sidebar.multiselect(key="verfahren_multi").set_value(["rs_orakel"])
    at.sidebar.selectbox(key="szenario_select").set_value(C.SZENARIEN.index("drift_0.01")).run(timeout=TIMEOUT)
    assert not at.exception
    assert any("mindestens ein Verfahren" in m.value for m in at.info)


@klein
def test_alle_punkte_und_laufauswahl():
    at = _fresh_app()
    for wert in at.selectbox(key="punkte_select").options:
        at.selectbox(key="punkte_select").select_index(at.selectbox(key="punkte_select").options.index(wert)).run(timeout=TIMEOUT)
        assert not at.exception
    lauf = at.selectbox(key="lauf_select")
    lauf.select_index(len(lauf.options) - 1).run(timeout=TIMEOUT)
    assert not at.exception


@klein
def test_zwangserkundung_und_kleiner_horizont():
    at = _fresh_app()
    at.sidebar.toggle(key="erkunden_toggle").set_value(True)
    at.sidebar.slider(key="t_slider").set_value(C.T_MIN)
    at.sidebar.selectbox(key="szenario_select").set_value(C.SZENARIEN.index("sprung_100")).run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]


def test_teuerster_fall_unter_zwei_minuten():
    """Alle Regler am Maximum: 30 Läufe, 10 000 Runden, sechs Verfahren mit Beta-Ziehungen, mit Sprüngen und Zwangserkundung."""
    at = _fresh_app()
    at.sidebar.multiselect(key="verfahren_multi").set_value(TEUER)
    at.sidebar.selectbox(key="szenario_select").set_value(C.SZENARIEN.index("sprung_100"))
    at.sidebar.toggle(key="erkunden_toggle").set_value(True)
    at.sidebar.slider(key="runs_slider").set_value(C.RUNS_MAX)
    at.sidebar.slider(key="t_slider").set_value(C.T_MAX)
    at.sidebar.number_input(key="seed_input").set_value(C.SEED_MAX)
    at.sidebar.select_slider(key="tau_slider").set_value(C.TAUS[-1])
    start = time.process_time()     # CPU-Zeit: die Wartezeit hängt an der Fremdlast des Rechners
    at.run(timeout=TIMEOUT)
    dauer = time.process_time() - start
    assert not at.exception, [str(e) for e in at.exception]
    assert dauer < 120, f"{dauer:.0f} s"


def test_die_kleine_rechnung_greift(kleine_rechnung):
    """Gegen einen Scheineffekt: Die App ruft die verkürzte Welt wirklich auf, mit der vollen Rundenzahl als Wunsch."""
    _fresh_app()
    assert kleine_rechnung == [C.DEFAULT_T]
