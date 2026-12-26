"""Die Welt ändert sich - Bandits ohne Stationarität - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Fünftes Stück der Reihe „Bandits: Entscheiden, während man lernt“. K Ladestationen, deren Erfolgswahrscheinlichkeit sich ändert: Gleitfenster, Abzinsung und Neustart gegen die stationären Verfahren.

Lauffähig mit: streamlit run app.py
"""

import numpy as np
import streamlit as st

import bwa_constants as C
import bwa_darstellung as D
import bwa_karte as K
import bwa_lauf as L
import bwa_urteile as U
import bwa_verfahren as V
import bwa_welt as W
from bwa_layout import dunkles_design, kopf_css
from bwa_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    merke,
    randomize_seed,
    seed_widget,
    sidebar_presets,
    sync_query_params,
    wert,
)

st.set_page_config(page_title="Die Welt ändert sich (Bandits) – Sebastian Hanisch", layout="wide")


@st.cache_resource(show_spinner=False, max_entries=6)
def _welt(szenario, T, runs, seed):
    return W.baue_welt(szenario, T, runs, seed)


@st.cache_resource(show_spinner=False, max_entries=24)
def _ergebnis(szenario, T, runs, seed, verfahren):
    return V.simuliere(verfahren, _welt(szenario, T, runs, seed), seed, record=True)


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in bwa_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🌦️ Die Welt ändert sich: Bandits ohne feste Regeln")
st.markdown(
    """
Ein Lagerroboter wählt in jeder Runde eine **Ladestation** und sieht nur, ob diese eine kurze Ladezeit geliefert hat. Bisher waren die Erfolgswahrscheinlichkeiten **fest**. Hier ändern sie sich:
durch seltene oder häufige **Sprünge** oder durch eine langsame **Drift**. Die Kernfrage: **Reicht es, alte Beobachtungen zu vergessen?** Die Demo vergleicht stationäre Verfahren mit **Gleitfenster**,
**Abzinsung** und **Neustart** (auch nach einer einfachen Wechselerkennung).
Dies ist das fünfte Stück einer Reihe zum **Bandit-Problem** (Entscheiden, während man lernt); die Wurzel ist die Demo „Bandit“.

Weiter unten: die **Gedächtnislänge τ**, **Wer gewinnt wann**, **sichtbarer gegen verdeckten Wandel**, ein **🧮 Beispiel von Hand**, **🚧 Wo die Annahmen enden** und **📐 Mathematische Formulierung**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/bandit-wandel-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Ein Lagerroboter wählt immer wieder eine **Ladestation** und sieht nur, ob diese eine kurze Ladezeit geliefert hat. Die Stationen bleiben aber nicht, wie sie sind: Sie ändern sich in **Sprüngen** oder langsam.

Die naheliegende Antwort ist, alte Erfahrungen zu **vergessen** oder nach einer erkannten Änderung neu anzufangen. Das kann helfen, wenn sich tatsächlich etwas ändert, und kostet, wenn alles gleich bleibt. Ein Wächter, der nur die gewählte Station beobachtet, kann außerdem übersehen, dass eine andere besser geworden ist. Die Demo lässt die Verfahren auf denselben erfundenen Stationen gegeneinander antreten.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/bandit-wandel-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So ist die Demo aufgebaut", expanded=True):
    st.markdown(
        """
1. **Die Welt** (Regler „Szenario“): fünf Stationen (im Nachbau drei). Bei Sprüngen liegt die beste 0,2 über der zweitbesten; bei jedem **Sprung** werden alle Raten neu gezogen und die beste Station wechselt. Bei **Drift** läuft jede Rate als Irrfahrt, der Abstand 0,2 gilt dort nur zu Beginn.
2. **Die Verfahren:** ohne Vergessen (Thompson, UCB1), mit **Gedächtnislänge τ** (Gleitfenster, Abzinsung, Neustart alle τ Runden), mit **Neustart nach Erkennung** eines Wechsels (CUSUM) und zum Vergleich mit **Orakel-Neustart**. Alle Neustartverfahren laufen mit Thompson Sampling (Beta(1,1)); andere Basisverfahren sind nicht gemessen.
3. **Der Maßstab:** der **dynamische Regret**, also was gegenüber der besten Station **jeder einzelnen Runde** liegen bleibt. Daneben steht der **statische** Regret gegen die beste feste Station; er kann negativ werden.

Die Abschnitte 2 bis 4 benutzen eine **vorgerechnete Tabelle** (100 Läufe, 10 000 Runden, Zufalls-Seed 2026); Abschnitt 1 rechnet live mit Ihren Einstellungen.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("🌍 Die Welt")
    sz_index = st.selectbox("Szenario", options=list(range(len(C.SZENARIEN))), format_func=lambda i: C.SZENARIO_NAMEN[C.SZENARIEN[i]], key="szenario_select",
                            help="Sprünge: zu zufälligen Zeitpunkten werden alle Raten neu gezogen. Drift: jede Rate macht je Runde einen kleinen Irrfahrt-Schritt. Nachbau und verdeckter Sprung ändern eine Station, der sichtbare Sprung vertauscht zwei.")
    st.header("🎰 Verfahren")
    verfahren = st.multiselect("Verfahren (höchstens 6)", options=list(C.VERFAHREN), format_func=lambda v: C.VERFAHREN_NAMEN[v], key="verfahren_multi", max_selections=C.MAX_VERFAHREN)
    if any(v in C.TAU_VERFAHREN for v in verfahren):
        seed_widget("tau_slider")
        tau = st.select_slider("Gedächtnislänge τ", options=list(C.TAUS), key="tau_slider",
                               help="Fensterlänge bei SW, Zerfall 1 − 1/τ bei Abzinsung, Abstand der Neustarts bei „alle τ Runden“. Kleines τ reagiert schnell, vergisst aber auch Gutes.")
        merke("tau_slider", tau)
    else:
        tau = wert("tau_slider")
    if "rs_cusum" in verfahren:
        seed_widget("h_slider")
        h = st.select_slider("Schwelle h des Detektors", options=list(C.H_WERTE), key="h_slider", help="Höhere Schwelle: weniger Fehlalarme, spätere Erkennung.")
        merke("h_slider", h)
        seed_widget("delta_slider")
        delta = st.select_slider("Toleranz δ des Detektors", options=list(C.DELTA_WERTE), format_func=lambda d: L.zahl(d, 2), key="delta_slider",
                                 help="Wie große Abweichungen der gewählten Station als Rauschen durchgehen. δ muss zur Größe des Wechsels passen (Abschnitt 2).")
        merke("delta_slider", delta)
        seed_widget("erkunden_toggle")
        erkunden = st.toggle("2 % Zwangserkundung", key="erkunden_toggle", help="In 2 % der Runden wird eine zufällige Station gewählt, damit der Detektor auch die anderen sieht.")
        merke("erkunden_toggle", erkunden)
    else:
        h, delta, erkunden = wert("h_slider"), wert("delta_slider"), wert("erkunden_toggle")
    st.header("🔢 Rechnung")
    runs = st.slider("Läufe", *bounds("runs_slider"), key="runs_slider", help="Unabhängige Wiederholungen (eigene Welt je Lauf); Mittel und Standardfehler stammen daraus.")
    T = st.slider("Runden T", *bounds("t_slider"), step=C.T_SCHRITT, key="t_slider", help="Länge eines Laufs. Die Sprünge verteilen sich auf die T Runden.")
    seed = st.number_input("Zufalls-Seed", *bounds("seed_input"), key="seed_input", step=1)
    st.button("🎲 Neue Welt", width="stretch", on_click=randomize_seed)

sync_query_params({"szenario_select": int(sz_index), "verfahren_multi": list(verfahren), "tau_slider": int(tau), "h_slider": int(h), "delta_slider": float(delta),
                   "erkunden_toggle": bool(erkunden), "runs_slider": int(runs), "t_slider": int(T), "seed_input": int(seed)})

szenario = C.SZENARIEN[sz_index]
einst = L.Einstellungen(szenario, tuple(v for v in C.VERFAHREN if v in verfahren), int(tau), int(h), float(delta), bool(erkunden), int(runs), int(T), int(seed))
welt = _welt(szenario, einst.T, einst.runs, einst.seed)

# --- 1. Live ------------------------------------------------------------------------------------------------------------------------------------

st.markdown(f"## 1️⃣ Die Welt und die Verfahren: {C.SZENARIO_NAMEN[szenario]}")
auszulassen = [v for v in einst.verfahren if not L.anwendbar(v, welt.sprungwelt)]
aktiv = [v for v in einst.verfahren if v not in auszulassen]
if auszulassen:
    st.caption("Bei Drift gibt es keine einzelnen Sprungzeiten: Der Orakel-Neustart wird ausgelassen.")
ergebnisse, namen = {}, {}
if aktiv:
    with st.spinner("Rechne die Läufe …"):
        for v in aktiv:
            ergebnisse[v] = _ergebnis(szenario, einst.T, einst.runs, einst.seed, L.baue(v, einst.tau, einst.h, einst.delta, einst.erkunden))
            namen[v] = L.beschriftung(v, einst)

if not ergebnisse:
    st.info("Bitte mindestens ein Verfahren in der Seitenleiste wählen.")
else:
    reihe = L.rangfolge(ergebnisse)
    wechsel = float(W.wechsel_der_besten(welt).mean())
    sortiert = np.sort(welt.theta, axis=2)
    abstand = float((sortiert[:, :, -1] - sortiert[:, :, -2]).mean())
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Kleinster dynamischer Regret", L.zahl(float(ergebnisse[reihe[0]].dyn.mean())), delta=C.VERFAHREN_NAMEN[reihe[0]].split(" (")[0], delta_color="off")
    m2.metric("Wechsel der besten Station", L.zahl(wechsel, 1), delta=f"je Lauf von {L.zahl(einst.T)} Runden", delta_color="off")
    m3.metric("Abstand beste / zweitbeste", L.zahl(abstand, 2), delta="Mittel über Runden und Läufe", delta_color="off")
    if "rs_cusum" in ergebnisse:
        m4.metric("Neustarts des Detektors", L.zahl(float(ergebnisse["rs_cusum"].neustarts.mean()), 1), delta="je Lauf", delta_color="off")
    else:
        m4.metric("Verfahren", f"{len(ergebnisse)}", delta=f"je {einst.runs} Läufe", delta_color="off")

    tabelle = []
    for v in reihe:
        e = ergebnisse[v]
        m, s = L.mittel_se(e.dyn)
        tabelle.append({"Verfahren": namen[v], "dynamischer Regret": f"{L.zahl(m)} ± {L.zahl(s)}", "statischer Regret": L.zahl(float(e.fest.mean())),
                        "Neustarts je Lauf": L.zahl(float(e.neustarts.mean()), 1)})
    st.dataframe(tabelle, hide_index=True, width="stretch")
    st.caption(f"Mittel ± Standardfehler über {einst.runs} Läufe, je T = {L.zahl(einst.T)} Runden. Alle Verfahren sehen dieselbe Welt und dieselben Münzwürfe.")
    art, text = U.verdikt_lauf(namen, ergebnisse, einst.runs)
    getattr(st, art)(text)
    statisch = U.verdikt_statisch(namen, ergebnisse)
    if statisch:
        getattr(st, statisch[0])(statisch[1])

st.markdown("### Ein Lauf im Zeitverlauf")
c1, c2 = st.columns(2)
with c1:
    lauf = st.selectbox("Gezeigter Lauf", options=list(range(einst.runs)), format_func=lambda i: f"Lauf {i + 1}", key="lauf_select")
with c2:
    gezeigt = st.selectbox("Punkte zeigen für", options=["(keine)"] + [v for v in aktiv], format_func=lambda v: namen.get(v, v), key="punkte_select")
akt_lauf = ergebnisse[gezeigt].aktionen[:, lauf] if gezeigt in ergebnisse else None
st.plotly_chart(D.build_welt(welt.theta[:, lauf], akt_lauf, namen.get(gezeigt)), width="stretch", key="welt")
st.caption("Linien: wahre Erfolgswahrscheinlichkeit je Station. Punkte: die in diesem Abschnitt am häufigsten gewählte Station des ausgewählten Verfahrens (auf der Höhe ihrer Rate).")
if ergebnisse:
    st.markdown("**Anteil der Züge an der jeweils besten Station**")
    st.plotly_chart(D.build_anteil(welt.theta, {v: e.aktionen for v, e in ergebnisse.items()}, namen), width="stretch", key="anteil")
    st.caption("Mittel über alle Läufe, je Abschnitt von einem Hundertstel der Runden. Nach einem Sprung fällt der Anteil ab und steigt wieder, wenn das Verfahren reagiert; bei Sprüngen zu verschiedenen Zeiten mittelt sich das.")
    st.markdown("**Dynamischer Regret, kumuliert**")
    st.plotly_chart(D.build_kurven(ergebnisse, namen), width="stretch", key="kurven")
    st.caption("Band: Mittel ± 2 Standardfehler. Ein Knick nach oben heißt: seit diesem Zeitpunkt verschenkt das Verfahren mehr.")

st.markdown("---")

# --- 2. tau und delta ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Gedächtnislänge: Welches τ?")
st.caption(f"Vorgerechnete Tabelle: 100 Läufe, 10 000 Runden, Zufalls-Seed 2026. Szenario aus der Seitenleiste: **{C.SZENARIO_NAMEN[szenario]}**. Stern: bestes τ je Familie auf dem Gitter; die Balken sind ± 2 Standardfehler.")
sweeps = {fam: K.sweep(szenario, fam) for fam in K.FAMILIEN}
linien = {"Thompson (stationär)": (K.mittel(szenario, "ts"), C.FARBEN["ts"]), "UCB1 (stationär)": (K.mittel(szenario, "ucb1"), C.FARBEN["ucb1"])}
st.plotly_chart(D.build_tau(sweeps, C.VERFAHREN_NAMEN, linien), width="stretch", key="tau_sweep")
art, text = U.verdikt_tau(szenario)
getattr(st, art)(text)

st.markdown("**Ein festes τ für alles?**")
zeilen = []
for fam in K.FAMILIEN:
    for t in C.TAUS:
        r = K.robustheit(fam, t)
        zeilen.append({"Verfahren": C.VERFAHREN_NAMEN[fam].split(" (")[0], "τ": t, "gut genug in": f"{r['szenarien_ok']} von {r['von']} Szenarien",
                       "ohne Wandel, Vielfaches von Thompson": L.zahl(r["stationaer_zu_ts"], 1), "schlimmstes Vielfaches des besten τ": L.zahl(r["groesste"], 1),
                       f"Regel erfüllt (Seed {C.TABELLE_SEED})": "ja" if r["klausel1"] and r["klausel2"] else "nein"})
st.dataframe(zeilen, hide_index=True, width="stretch", height=360)
beide = [(fam, t) for fam in K.FAMILIEN for t in C.TAUS if K.robustheit(fam, t)["klausel1"] and K.robustheit(fam, t)["klausel2"]]
beide_text = ", ".join(f"{C.VERFAHREN_NAMEN[f].split(' (')[0]} mit τ = {t}" for f, t in beide) if beide else "keines"
st.info(
    f"Die Regel dieser Demo: ein τ0 gilt als robust, wenn es in mindestens {C.ROBUST_MINDESTENS} der {len(C.ROBUSTHEIT_SZENARIEN)} nichtstationären Szenarien (1 bis 100 Sprünge, vier Driften) höchstens das "
    f"{L.zahl(C.ROBUST_FAKTOR, 1)}-fache des besten τ derselben Familie kostet **und** ohne Wandel höchstens das {L.zahl(C.ROBUST_STATIONAER)}-fache von stationärem Thompson. "
    f"**Kein τ erfüllt die Regel verlässlich.** Auf dem Zufalls-Seed der Tabelle erfüllt sie nur: {beide_text}. Auf {len(C.GEGEN_SEEDS)} weiteren Zufalls-Seeds ({', '.join(str(s) for s in C.GEGEN_SEEDS)}) "
    f"fällt D-Thompson mit τ = 2500 jedes Mal durch (höchstens 7 von {len(C.ROBUSTHEIT_SZENARIEN)}). "
    f"SW-UCB und D-UCB erfüllen die zweite Bedingung bei keinem τ des Gitters (kleinstes Vielfaches ohne Wandel: "
    f"{L.zahl(min(K.robustheit(f, t)['stationaer_zu_ts'] for f in ('sw_ucb', 'd_ucb') for t in C.TAUS), 1)}), obwohl SW-UCB auf dem Seed der Tabelle ab τ = 2500 die erste erfüllt."
)

st.markdown("### Der Detektor hängt an δ und h")
st.plotly_chart(D.build_delta(K.delta_sweep(szenario), linien), width="stretch", key="delta_sweep")
st.caption("CUSUM-Neustart mit h = 8 auf der vorgerechneten Tabelle, Toleranz δ variiert. In den Sprung-Szenarien ist der Abstand beste / zweitbeste Station nach jedem Sprung 0,2. Waagrecht: UCB1 und Thompson ohne Neustart.")
h_werte = {(u, h): K.mittel(f"sprung_{u}", f"rs_cusum:h{h}:d0.1:e0") for u, h in ((1, 4), (3, 4), (10, 32))}
ohne = {u: K.mittel(f"sprung_{u}", K.bestes(f"sprung_{u}", K.stationaere(f"sprung_{u}"))) for u in (1, 3, 10)}
st.caption(
    f"**Auch die Schwelle h zählt** (δ = 0,1, Tabelle): Mit h = 4 kostet der Neustart bei 1 und 3 Sprüngen {L.zahl(h_werte[(1, 4)])} und {L.zahl(h_werte[(3, 4)])} "
    f"(bestes Verfahren ohne Vergessen: {L.zahl(ohne[1])} und {L.zahl(ohne[3])}), mit h = 32 bei 10 Sprüngen {L.zahl(h_werte[(10, 32)])} (gegen {L.zahl(ohne[10])})."
)

st.markdown("---")

# --- 3. Wer gewinnt wann ----------------------------------------------------------------------------------------------------------------------------

st.subheader("🧭 Wer gewinnt wann?")
st.caption("Dynamischer Regret bei T = 10 000, Mittel über 100 Läufe (vorgerechnet). Fenster/Abzinsung: beste Familie und bestes τ nachträglich je Szenario (optimistisch). CUSUM: h = 8, δ = 0,1. Sieger unter dem besten Verfahren ohne Vergessen, dem besten Fenster und CUSUM.")
tabelle = []
for s in C.SZENARIEN:
    z = K.karte_zeile(s)
    tabelle.append({
        "Szenario": C.SZENARIO_NAMEN[s],
        "Thompson": L.zahl(K.mittel(s, "ts")),
        "UCB1": L.zahl(K.mittel(s, "ucb1")),
        "Kontrolle τ = ∞": L.zahl(K.mittel(s, "sw_ucb:inf")),
        "bestes Fenster / Abzinsung": f"{L.zahl(K.mittel(s, z['fenster']))} ({K.name_zu(z['fenster'])})",
        "CUSUM h = 8": L.zahl(K.mittel(s, z["cusum"])),
        "Orakel-Neustart": L.zahl(K.mittel(s, "rs_orakel")) if z["orakel"] else "–",
        "Sieger": K.name_zu(z["sieger"], kurz=True),
        "Abstand in SE": "0,0" if z["in_se"] == 0 else L.zahl(z["in_se"], 1),
    })
st.dataframe(tabelle, hide_index=True, width="stretch", height=495)
art, text = U.verdikt_karte_zeile(K.karte_zeile(szenario))
getattr(st, art)(text)
st.caption(
    "„Kontrolle τ = ∞“ ist SW-UCB ohne Fenster: dieselbe schmalere Weite (ξ = 0,6 statt 2 bei UCB1), aber kein Vergessen. Bei 0 bis 3 Sprüngen und Drift bis σ = 0,003 liegt sie vor UCB1: dort kommt ein Teil eines Vorsprungs "
    "von SW-UCB aus der Weite. Bei 10 bis 100 Sprüngen und Drift ab σ = 0,01 ist die schmale Weite ohne Vergessen dagegen schlechter als UCB1. "
    "Die Urteile gelten für den Zufalls-Seed der Tabelle; bei Drift σ = 0,001, 0,003 und 0,03 ist der Abstand zwischen CUSUM und dem besten Verfahren ohne Vergessen knapp und hängt am Seed."
)

st.markdown("---")

# --- 4. sichtbar gegen verdeckt -------------------------------------------------------------------------------------------------------------------

st.subheader("🔍 Sichtbarer oder verdeckter Wandel")
st.caption(
    "Drei Fälle mit nur einem bzw. zwei Wechseln (vorgerechnet). **Verdeckt:** eine andere Station steigt auf den bisher besten Wert + 0,2, die alte beste bleibt wie sie war. "
    "**Sichtbar:** dieselbe Zeit und dieselbe Station, aber sie tauscht den Wert mit der alten besten. **Nachbau:** Simulationsbeispiel von Garivier und Moulines nach dem Text (K = 3; Station 3 steigt von Runde 3000 bis 4999 auf 0,9)."
)
versuch = []
for schl, name in (("ts", "Thompson"), ("ucb1", "UCB1"), ("sw_ts:1214", "SW-Thompson τ = 1214"), ("sw_ucb:1214", "SW-UCB τ = 1214"), ("rs_cusum:h8:d0.1:e0", "CUSUM (h = 8, δ = 0,1)"),
                   ("rs_cusum:h8:d0.1:e0.02", "CUSUM mit 2 % Erkundung"), ("rs_orakel", "Orakel-Neustart")):
    zeile = {"Verfahren": name}
    for s in ("sichtbar", "verdeckt", "nachbau"):
        zeile[{"sichtbar": "sichtbarer Sprung", "verdeckt": "verdeckter Sprung", "nachbau": "Nachbau (K = 3)"}[s]] = f"{L.zahl(K.mittel(s, schl))} ± {L.zahl(K.se(s, schl))}"
    versuch.append(zeile)
st.dataframe(versuch, hide_index=True, width="stretch")
st.caption("Dynamischer Regret, Mittel ± Standardfehler über 100 Läufe. Die beiden Versuche unterscheiden sich auch in der Höhe des neuen besten Werts (verdeckt höher); sie trennen Sichtbarkeit nicht sauber von der Sprunggröße.")
diff_cus, se_cus = K.vergleich("verdeckt", "rs_cusum:h8:d0.1:e0", "sw_ts:1214")
st.info(
    f"Beim **sichtbaren** Sprung kostet CUSUM {L.zahl(K.mittel('sichtbar', 'rs_cusum:h8:d0.1:e0'))} gegen {L.zahl(K.mittel('sichtbar', 'sw_ts:1214'))} bei SW-Thompson (τ = 1214); "
    f"beim **verdeckten** {L.zahl(K.mittel('verdeckt', 'rs_cusum:h8:d0.1:e0'))} gegen {L.zahl(K.mittel('verdeckt', 'sw_ts:1214'))} "
    f"(Differenz {L.zahl(diff_cus)} = {L.zahl(se_cus, 1)} Standardfehler). Der Detektor prüft nur die gewählte Station; steigt eine andere, kann ihm das lange verborgen bleiben. "
    f"Empfindlicher eingestellt kostet er im verdeckten Fall nur {L.zahl(K.mittel('verdeckt', 'rs_cusum:h4:d0.1:e0'))} (h = 4) bzw. {L.zahl(K.mittel('verdeckt', 'rs_cusum:h8:d0.03:e0'))} (δ = 0,03) und löst dabei "
    f"{L.zahl(K.neustarts('verdeckt', 'rs_cusum:h4:d0.1:e0'), 1)} bzw. {L.zahl(K.neustarts('verdeckt', 'rs_cusum:h8:d0.03:e0'), 1)} Neustarts je Lauf aus statt {L.zahl(K.neustarts('verdeckt', 'rs_cusum:h8:d0.1:e0'), 1)}; "
    "vermutlich bringen die Neustarts die anderen Stationen wieder ins Spiel. "
    f"Der Preis: Beim sichtbaren Sprung kostet h = 4 dann {L.zahl(K.mittel('sichtbar', 'rs_cusum:h4:d0.1:e0'))} statt {L.zahl(K.mittel('sichtbar', 'rs_cusum:h8:d0.1:e0'))}, "
    f"ohne Wandel {L.zahl(K.mittel('sprung_0', 'rs_cusum:h4:d0.1:e0'))} statt {L.zahl(K.mittel('sprung_0', 'rs_cusum:h8:d0.1:e0'))}. Gemessen ist nur dieser eine Aufbau."
)

st.markdown("---")

with st.expander("🧮 Beispiel von Hand: SW-UCB und zwei Regrets"):
    st.markdown(
        r"""
**Gleitfenster (SW-UCB), Fenster $\tau = 3$, $\xi = 0{,}6$.** Vier Züge: Stationen $(1, 2, 1, 1)$, Belohnungen $(1, 0, 1, 0)$. Vor Runde 5 gilt nur das Fenster der letzten drei Züge $(2, 1, 1)$ mit Belohnungen $(0, 1, 0)$:

* Station 1: 2 Züge, Mittel $1/2$, Weite $\sqrt{0{,}6 \ln 3 / 2} = 0{,}5741$, **Index $1{,}0741$**.
* Station 2: 1 Zug, Mittel $0$, Weite $\sqrt{0{,}6 \ln 3} = 0{,}8119$, **Index $0{,}8119$**.

Station 1 wird gewählt. Der Zug 1 aus Runde 1 ist aus dem Fenster gefallen.

**Zwei Regrets.** Vier Runden, $\theta_1 = (1,1,0,0)$, $\theta_2 = (0,0,1,1)$.

* „Immer Station 1“: Ertrag 2. Dynamisch (gegen die beste Station je Runde, Ertrag 4): **2**. Statisch (gegen die beste feste Station, Ertrag 2): **0**.
* „1, 1, 2, 2“: Ertrag 4. Dynamisch **0**, statisch **−2**: besser als jede feste Station.

Die Tests `tests/test_algorithm.py` rechnen das nach.
        """
    )

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **Die Sprunghäufigkeit ist bekannt** | Die Theorie zur Fensterlänge braucht T und die Zahl der Sprünge; hier ist τ ein Regler. Ein festes τ kann in einem Szenario gut und im anderen schlecht sein (Tabelle oben). | adaptive Verfahren (nicht Teil der Demo) |
| **Der Wandel ist an der gewählten Station sichtbar** | Ein Sprung an einer anderen Station kann einem Detektor, der nur die gewählte prüft, lange verborgen bleiben (verdeckter Sprung). | Zwangserkundung (2 % halfen beim verdeckten Sprung nur wenig) |
| **Der Detektor ist passend eingestellt** | δ passend zum Abstand 0,2 und h passend zur Sprunghäufigkeit: die Abstimmung wandert von τ zu δ und h. | – |
| **Die Welt ist stückweise fest oder driftet als Irrfahrt** | Periodischer und vom Spieler ausgelöster Wandel ist nirgends in der Reihe untersucht. | vorab festgelegte Gegnerfolgen: Stück „Gegner statt Zufall“ (kein EXP3.S) |
| **Fünf Stationen, Abstand 0,2 nach jedem Sprung, T = 10 000** | Die Zahlen gelten für dieses Vehikel (bei Drift nur zu Beginn Abstand 0,2, im Nachbau drei Stationen); andere Größen sind nicht gemessen. | – |

**Weiter in der Reihe:** [Kontextuelle Bandits](https://sebastianhanisch-kontext-bandit-demo.streamlit.app/) (der beste Arm hängt von Merkmalen ab), [Gegner statt Zufall](https://sebastianhanisch-bandit-gegner-demo.streamlit.app/) (die Erträge sind vorab gegen den Spieler festgelegt)
und die Wurzel [Bandit](https://sebastianhanisch-bandit-demo.streamlit.app/).
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/bandit-wandel-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind $K$ Stationen mit Erfolgswahrscheinlichkeiten $\theta_k(t)$, die sich mit der Runde $t$ ändern und unbekannt sind. In jeder Runde wird eine Station gewählt und ein Erfolg oder Misserfolg beobachtet. Gesucht ist eine Wahlregel mit kleinem Regret gegenüber der besten Station jeder einzelnen Runde.

| Symbol | Bedeutung |
|---|---|
| $K$, $T$ | Zahl der Stationen bzw. der Runden |
| $\theta_k(t)$ | Erfolgswahrscheinlichkeit der Station $k$ in Runde $t$ |
| $\tau$ | Gedächtnislänge: wie weit zurück Beobachtungen zählen |
| $h$, $\delta$ | Schwelle und Toleranz des Detektors, der einen Wechsel erkennt |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/bandit-wandel-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Gegeben und gesucht.** Gegeben sind $K$ Stationen mit Erfolgswahrscheinlichkeiten $\theta_k(t)$, die sich mit der Runde $t$ ändern, und unbekannt sind. In jeder Runde wählt man $a_t$ und sieht $X_t \in \{0, 1\}$ mit $\Pr(X_t = 1) = \theta_{a_t}(t)$. Gesucht ist eine Regel mit kleinem

$$R_{\text{dyn}}(T) = \sum_{t=1}^{T} \Big[\max_k \theta_k(t) - \theta_{a_t}(t)\Big], \qquad R_{\text{fest}}(T) = \max_k \sum_{t=1}^{T} \theta_k(t) - \sum_{t=1}^{T} \theta_{a_t}(t) \;\le\; R_{\text{dyn}}(T).$$

| Symbol | Bedeutung |
|---|---|
| $\tau$ | Gedächtnislänge: Fenster, bzw. Zerfall $\gamma = 1 - 1/\tau$ |
| $\xi$ | Weite der UCB-Regeln von Garivier und Moulines (hier $0{,}6$, $B = 1$) |
| $N_t(k)$, $\bar X_t(k)$ | Zahl der Züge und mittlerer Ertrag der Station $k$ im Gedächtnis |
| $h$, $\delta$ | Schwelle und Toleranz des Detektors |

**SW-UCB:** Index $\bar X_t(k) + \sqrt{\xi \ln \min(t, \tau) / N_t(k)}$ aus den letzten $\tau$ Zügen. **D-UCB:** dasselbe mit Gewichten $\gamma^{t-1-s}$ und Weite $2\sqrt{\xi \ln n_t / N_t(k)}$, $n_t = \sum_k N_t(k)$.
**Thompson-Fenster und -Abzinsung** (Fenster: eigene Übertragung; Abzinsung wie das dTS von Raj und Kalyani, arXiv 1707.09727): Ziehung aus Beta$(1 + S_t(k), 1 + F_t(k))$ mit den Erfolgen und Misserfolgen im Gedächtnis.
**Detektor** (eigene Übertragung): auf der gewählten Station, sobald sie seit dem letzten Neustart 20-mal gezogen wurde, mit Abweichung $x = X_t - \bar X$:
$u \leftarrow \max(0, u + x - \delta)$, $d \leftarrow \max(0, d - x - \delta)$; Alarm bei $u > h$ oder $d > h$, dann wird alles zurückgesetzt.
Alle Neustartverfahren (alle $\tau$ Runden, Detektor, Orakel) setzen **Thompson Sampling** mit Beta$(1, 1)$ zurück.

**Was die Literatur sagt** (nur als gelesene Sätze, Beweise nicht durchgearbeitet): Für stückweise feste Raten mit bekannter Wechselzahl $\Upsilon$ und bekanntem $T$ empfehlen Garivier und Moulines (arXiv 0805.3415, erste Fassung, Bemerkung 9) $\tau = 2B\sqrt{T \ln T / \Upsilon}$.
Ihr Satz 13 und Bemerkung 16 sowie Lattimore und Szepesvári (Satz 31.2): Zu jedem Verfahren mit logarithmischem Regret ohne Wandel gibt es Instanzen mit wenigen Wechseln, auf denen sein Regret mindestens von der Größenordnung $T / \ln T$ ist.
Das ist eine asymptotische Aussage über den schlechtesten Fall, nicht über jeden Wechsel.
Anmerkung 2 zu Satz 31.2: keine Wahl von $\gamma$ oder $\tau$ erreicht Minimax-Regret $\sqrt{T \ln T}$. Ein Neustart bei **bekannten** Wechselzeiten ist dort belegt (Gl. 31.4), ein Neustart mit Erkennung nicht.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
