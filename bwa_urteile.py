"""Verdikte der App als reine Funktionen (Text und Art). Jede Aussage nennt ihre Grundlage: Zahl der Läufe, Abstand in Standardfehlern, Szenario."""

import bwa_constants as C
import bwa_karte as K
import bwa_lauf as L

_GERINGSTER_VERTRAUBARER = 2   # Ein Standardfehler braucht mindestens zwei Läufe


def verdikt_lauf(namen: dict, ergebnisse: dict, runs: int) -> tuple[str, str]:
    """Wer liegt in diesem Lauf vorn? `namen`: {Verfahren: Anzeigename}, `ergebnisse`: {Verfahren: Ergebnis mit .dyn je Lauf}."""
    if not ergebnisse:
        return "info", "Wählen Sie mindestens ein Verfahren aus."
    if len(ergebnisse) == 1:
        v = next(iter(ergebnisse))
        m, s = L.mittel_se(ergebnisse[v].dyn)
        return "info", f"Nur ein Verfahren gewählt: {namen[v]} hat im Mittel über {runs} Läufe einen dynamischen Regret von {L.zahl(m)} ± {L.zahl(s)}. Zum Vergleich ein zweites dazunehmen."
    reihe = L.rangfolge(ergebnisse)
    erster, zweiter = reihe[0], reihe[1]
    m1 = L.mittel_se(ergebnisse[erster].dyn)[0]
    m2 = L.mittel_se(ergebnisse[zweiter].dyn)[0]
    diff, se = L.gepaart(ergebnisse[zweiter].dyn, ergebnisse[erster].dyn)
    k = L.abstand_in_se(diff, se)
    if diff <= 1e-9:
        return "info", f"Gleichstand: {namen[erster]} und {namen[zweiter]} haben im Mittel denselben dynamischen Regret ({L.zahl(m1)}) über {runs} Läufe."
    if k > C.SIGNIFIKANT_SE:
        return "success", (f"**{namen[erster]}** liegt vorn: dynamischer Regret {L.zahl(m1)} gegen {L.zahl(m2)} beim Zweiten ({namen[zweiter]}), "
                           f"Abstand {L.zahl(diff)} = {_se_text(k)} Standardfehler der gepaarten Differenz über {runs} Läufe. Gilt für dieses Szenario und diese Parameter.")
    return "info", (f"Kein klarer Sieger: {namen[erster]} ({L.zahl(m1)}) und {namen[zweiter]} ({L.zahl(m2)}) liegen {_se_text(k)} Standardfehler auseinander "
                    f"(Schwelle {L.zahl(C.SIGNIFIKANT_SE)}). Mehr Läufe machen den Vergleich schärfer.")


def _se_text(k: float) -> str:
    if k == float("inf"):
        return "beliebig viele"
    return L.zahl(k, 1)


def verdikt_statisch(namen: dict, ergebnisse: dict) -> tuple[str, str] | None:
    """Warnung, wenn der Regret gegen die beste feste Station negativ ist, obwohl gegen die beste Station je Runde Geld liegen bleibt."""
    negativ = [(v, float(e.fest.mean()), float(e.dyn.mean())) for v, e in ergebnisse.items() if e.fest.mean() < 0]
    if not negativ:
        return None
    v, f, d = max(negativ, key=lambda z: z[2])
    return "warning", (f"Der **statische** Regret (gegen die beste feste Station) von {namen[v]} ist negativ ({L.zahl(f)}): besser als jede feste Wahl. "
                       f"Das allein heißt noch nicht, dass es gut ist: gegen die beste Station **je Runde** (dynamisch) verschenkt es {L.zahl(d)}.")


def verdikt_tau(szenario: str) -> tuple[str, str]:
    """Aus der vorgerechneten Tabelle: bestes τ je Familie; liegt es am Rand des Gitters, wird das gesagt."""
    teile, rand = [], []
    for fam in ("sw_ucb", "d_ucb", "sw_ts", "d_ts", "rs_per"):
        t, m = K.bestes_tau(szenario, fam)
        teile.append(f"{C.VERFAHREN_NAMEN[fam].split(' (')[0]}: τ = {t} ({L.zahl(m)})")
        if t in (C.TAUS[0], C.TAUS[-1]):
            rand.append(f"{C.VERFAHREN_NAMEN[fam].split(' (')[0]}")
    text = "Bestes τ auf dem Gitter in diesem Szenario (Mittel über 100 Läufe): " + "; ".join(teile) + "."
    if rand:
        text += f" Bei {', '.join(rand)} liegt das beste τ am Rand des Gitters: ein inneres Optimum ist dort nicht gemessen."
    ohne = [C.VERFAHREN_NAMEN[fam].split(" (")[0] for fam in K.FAMILIEN if K.sweep(szenario, fam)[-1][1] < K.bestes_tau(szenario, fam)[1]]
    if ohne:
        text += f" Ohne Vergessen (τ = ∞) ist hier sogar besser als jedes τ des Gitters bei: {', '.join(ohne)}."
    if szenario == "nachbau" and K.bestes_tau(szenario, "rs_per")[0] == 2500:
        text += " Beim Neustart alle τ Runden ist τ = 2500 hier kein Befund: Sein Neustart bei Runde 5000 fällt zufällig mit dem zweiten Wechsel zusammen."
    return "info", text


def verdikt_karte_zeile(zeile: dict) -> tuple[str, str]:
    """Verdikt zur Zeile der Karte für das gewählte Szenario."""
    s = zeile["szenario"]
    sieger, zweiter = zeile["sieger"], zeile["zweiter"]
    ms, mz = K.mittel(s, sieger), K.mittel(s, zweiter)
    k = zeile["in_se"]
    if k <= C.SIGNIFIKANT_SE:
        return "info", (f"In diesem Szenario sind {K.name_zu(sieger)} ({L.zahl(ms)}) und {K.name_zu(zweiter)} ({L.zahl(mz)}) nicht klar getrennt "
                        f"({_se_text(k)} Standardfehler; Voraussetzung: 100 Läufe, Parameter je Familie nachträglich auf denselben Läufen gewählt).")
    return "success", (f"In diesem Szenario liegt **{K.name_zu(sieger)}** vorn: {L.zahl(ms)} gegen {L.zahl(mz)} ({K.name_zu(zweiter)}), {_se_text(k)} Standardfehler Abstand. "
                       "Verglichen sind das beste Verfahren ohne Vergessen, das beste Fenster bzw. die beste Abzinsung (τ nachträglich gewählt) und CUSUM mit h = 8, δ = 0,1.")
