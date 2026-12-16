"""Plotly-Abbildungen (alle Achsen fest, damit Touch-Scrollen nicht am Diagramm hängt)."""

import numpy as np
import plotly.graph_objects as go

import bwa_constants as C
import bwa_lauf as L

_PUNKTE = 500  # so viele Stützstellen je Pfad genügen für die Darstellung


def _fest(fig, **layout):
    fig.update_layout(margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", yanchor="top", y=-0.18, x=0), **layout)
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _abschnitte(T: int, n: int = 100) -> list:
    """Grenzen (von, bis) von höchstens n etwa gleich langen Abschnitten."""
    n = min(n, T)
    g = np.linspace(0, T, n + 1).astype(int)
    return [(a, b) for a, b in zip(g[:-1], g[1:]) if b > a]


def anteil_beste(theta: np.ndarray, aktionen: np.ndarray, abschnitte: list) -> np.ndarray:
    """Je Abschnitt der Anteil der Züge (über alle Läufe), die an einer Station mit der höchsten Rate dieser Runde gemacht wurden."""
    zeilen = np.arange(theta.shape[1])
    trifft = theta[np.arange(theta.shape[0])[:, None], zeilen[None, :], aktionen] >= theta.max(axis=2)
    return np.array([trifft[a:b].mean() for a, b in abschnitte])


def haeufigste_station(aktionen_lauf: np.ndarray, abschnitte: list, K: int) -> np.ndarray:
    """Je Abschnitt die am häufigsten gewählte Station eines Laufs (kleinster Index bei Gleichstand)."""
    return np.array([np.bincount(aktionen_lauf[a:b].astype(int), minlength=K).argmax() for a, b in abschnitte])


def build_welt(theta_lauf: np.ndarray, aktionen_lauf: np.ndarray | None, name: str | None) -> go.Figure:
    """Die Raten eines Laufs über die Zeit; optional Punkte: die je Abschnitt am häufigsten gewählte Station eines Verfahrens."""
    T, K = theta_lauf.shape
    schritt = max(1, T // _PUNKTE)
    x = np.arange(0, T, schritt)
    fig = go.Figure()
    for k in range(K):
        fig.add_trace(go.Scatter(x=x + 1, y=theta_lauf[x, k], mode="lines", name=f"Station {k + 1}", line=dict(color=C.STATION_FARBEN[k], width=1.6, shape="hv")))
    if aktionen_lauf is not None:
        ab = _abschnitte(T, 100)
        st_ = haeufigste_station(aktionen_lauf, ab, K)
        mitte = np.array([(a + b) // 2 for a, b in ab])
        fig.add_trace(go.Scatter(x=mitte + 1, y=theta_lauf[mitte, st_], mode="markers", name=f"meist gewählt: {name}",
                                 marker=dict(color=[C.STATION_FARBEN[k] for k in st_], size=8, line=dict(color="#222222", width=1))))
    fig.update_yaxes(title_text="Erfolgswahrscheinlichkeit", range=[0, 1])
    fig.update_xaxes(title_text="Runde")
    return _fest(fig, height=360)


def build_anteil(theta: np.ndarray, aktionen: dict, namen: dict) -> go.Figure:
    """Anteil der Züge an der jeweils besten Station je Abschnitt, Mittel über alle Läufe."""
    T = theta.shape[0]
    ab = _abschnitte(T, 100)
    mitte = [(a + b) // 2 + 1 for a, b in ab]
    fig = go.Figure()
    for v, akt in aktionen.items():
        fig.add_trace(go.Scatter(x=mitte, y=100 * anteil_beste(theta, akt, ab), mode="lines", name=namen[v], line=dict(color=C.FARBEN[v], width=2)))
    fig.update_yaxes(title_text="% an der besten Station", range=[0, 102])
    fig.update_xaxes(title_text="Runde")
    return _fest(fig, height=330)


def build_kurven(ergebnisse: dict, namen: dict) -> go.Figure:
    """Kumulierter dynamischer Regret je Verfahren: Mittel über die Läufe, Band = ± 2 Standardfehler."""
    fig = go.Figure()
    for v, erg in ergebnisse.items():
        x = erg.zeiten
        m = erg.kurve.mean(axis=1)
        s = erg.kurve.std(axis=1, ddof=1) / np.sqrt(erg.kurve.shape[1])
        farbe = C.FARBEN[v]
        r, g, b = (int(farbe[i:i + 2], 16) for i in (1, 3, 5))
        fig.add_trace(go.Scatter(x=np.concatenate([x, x[::-1]]), y=np.concatenate([m + 2 * s, (m - 2 * s)[::-1]]), fill="toself", fillcolor=f"rgba({r},{g},{b},0.15)",
                                 line=dict(width=0), hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=x, y=m, mode="lines", name=namen[v], line=dict(color=farbe, width=2.2)))
    fig.update_yaxes(title_text="dynamischer Regret", rangemode="tozero")
    fig.update_xaxes(title_text="Runde")
    return _fest(fig, height=380)


def _tau_text(t) -> str:
    return "∞" if t is None else str(t)


def build_tau(sweeps: dict, namen: dict, linien: dict) -> go.Figure:
    """Regret gegen die Gedächtnislänge τ (vorgerechnet). `sweeps`: {Familie: [(τ, Mittel, SE)]}; `linien`: {Name: Wert} als waagrechte Vergleichslinien."""
    fig = go.Figure()
    for fam, z in sweeps.items():
        x = [_tau_text(t) for t, _, _ in z]
        y = [m for _, m, _ in z]
        best = min((i for i in range(len(z)) if z[i][0] is not None), key=lambda i: (y[i], i))
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines+markers", name=namen[fam], line=dict(color=C.FARBEN[fam]), error_y=dict(type="data", array=[2 * s for _, _, s in z], visible=True, width=2),
                                 marker=dict(size=[13 if i == best else 7 for i in range(len(z))], symbol=["star" if i == best else "circle" for i in range(len(z))])))
    xs = [_tau_text(t) for t in list(C.TAUS) + [None]]
    for name, (y, farbe) in linien.items():
        fig.add_trace(go.Scatter(x=xs, y=[y] * len(xs), mode="lines", name=name, line=dict(color=farbe, dash="dash", width=1.5)))
    fig.update_xaxes(title_text="Gedächtnislänge τ (Fenster, Zerfall 1 − 1/τ bzw. Neustartperiode); ∞ = ohne Vergessen", type="category", categoryorder="array", categoryarray=xs)
    fig.update_yaxes(title_text="dynamischer Regret bei T = 10 000", type="log")
    return _fest(fig, height=440)


def build_delta(zeilen: list, linien: dict) -> go.Figure:
    """CUSUM-Neustart (h = 8) gegen die Toleranz δ (vorgerechnet)."""
    x = [L.zahl(d, 2) for d, _, _ in zeilen]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=[m for _, m, _ in zeilen], mode="lines+markers", name="CUSUM-Neustart (h = 8)", line=dict(color=C.FARBEN["rs_cusum"]),
                             error_y=dict(type="data", array=[2 * s for _, _, s in zeilen], visible=True, width=2)))
    for name, (y, farbe) in linien.items():
        fig.add_trace(go.Scatter(x=x, y=[y] * len(x), mode="lines", name=name, line=dict(color=farbe, dash="dash", width=1.5)))
    fig.update_xaxes(title_text="Toleranz δ des Detektors", type="category")
    fig.update_yaxes(title_text="dynamischer Regret bei T = 10 000", rangemode="tozero")
    return _fest(fig, height=320)
