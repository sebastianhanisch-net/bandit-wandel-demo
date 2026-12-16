"""Gemeinsame Pfade und Fixtures."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bwa_welt import Welt  # noqa: E402


KURZ_T = 500     # Runden der Oberflächentests


@pytest.fixture
def kleine_rechnung(monkeypatch):
    """Oberflächentests bedienen dieselbe App, aber jede Welt hat höchstens KURZ_T Runden: geprüft werden Bedienung und Darstellung, keine Zahlen.
    Die Zahlen prüfen die übrigen Tests; der teuerste Fall und die Standardseite laufen in voller Größe. Der Zwischenspeicher der App wird davor und danach geleert."""
    import streamlit as st

    import bwa_welt

    echt = bwa_welt.baue_welt
    aufrufe = []

    def kurz(szenario, T, laeufe, seed):
        aufrufe.append(T)
        return echt(szenario, min(T, KURZ_T), laeufe, seed)

    monkeypatch.setattr(bwa_welt, "baue_welt", kurz)
    st.cache_resource.clear()
    yield aufrufe
    st.cache_resource.clear()


@pytest.fixture
def zwei_haelften():
    """Handrechnung des Regrets (messreihe_03_b_hand.py): θ_1 = (1, 1, 0, 0), θ_2 = (0, 0, 1, 1), ein Lauf."""
    theta = np.array([[[1.0, 0.0]], [[1.0, 0.0]], [[0.0, 1.0]], [[0.0, 1.0]]])
    w = np.zeros((4, 1), dtype=bool)
    w[2] = True
    return Welt(theta, w, True)
