"""Rechnet die vorgerechneten Tabellen: bwa_tabellen.json (100 Läufe, T = 10 000, Zufalls-Seed 2026, alle Szenarien, alle Verfahren und Parameter) und bwa_gegenprobe.json
(die Zellen aus bwa_karte.zellen_der_gegenprobe auf den Seeds C.GEGEN_SEEDS).

Aufruf (im Demo-Ordner):  python tools/bwa_tabellen.py [--prozesse N] [--nur-gegenprobe]
Die Rechnung ist über den zählerbasierten Zufall unabhängig von der Aufteilung auf Prozesse; die Suite rechnet Stichproben nach (tests/test_claims.py)."""

import argparse
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import scipy  # noqa: E402

import bwa_constants as C  # noqa: E402
import bwa_karte as K  # noqa: E402
import bwa_verfahren as V  # noqa: E402
import bwa_welt as W  # noqa: E402

_WELTEN = {}


def _welt(szenario, seed=C.TABELLE_SEED):
    if (szenario, seed) not in _WELTEN:
        _WELTEN.clear()
        _WELTEN[(szenario, seed)] = W.baue_welt(szenario, C.TABELLE_T, C.TABELLE_LAEUFE, seed)
    return _WELTEN[(szenario, seed)]


def rechne_gegen(aufgabe):
    seed, szenario, schluessel = aufgabe
    erg = V.simuliere(K.verfahren_zu(schluessel, szenario), _welt(szenario, seed), seed)
    return seed, szenario, schluessel, [round(float(x), 2) for x in erg.dyn]


def gegenprobe(prozesse):
    t0 = time.perf_counter()
    aufgaben = [(seed, s, k) for seed in C.GEGEN_SEEDS for s, k in K.zellen_der_gegenprobe()]
    ergebnis = {str(seed): {} for seed in C.GEGEN_SEEDS}
    with ProcessPoolExecutor(max_workers=prozesse) as pool:
        for i, (seed, s, k, dyn) in enumerate(pool.map(rechne_gegen, aufgaben)):
            ergebnis[str(seed)].setdefault(s, {})[k] = dyn
            if i % 20 == 0:
                print(f"Gegenprobe {i}/{len(aufgaben)} nach {time.perf_counter() - t0:.0f} s", flush=True)
    daten = {"meta": _meta() | {"seeds": list(C.GEGEN_SEEDS)}, "seeds": ergebnis}
    (ROOT / C.GEGEN_DATEI).write_text(json.dumps(daten, separators=(",", ":")), encoding="utf-8")
    print(f"fertig: {len(aufgaben)} Zellen in {time.perf_counter() - t0:.0f} s, {(ROOT / C.GEGEN_DATEI).stat().st_size / 1024:.0f} KB")


def _meta():
    return {"T": C.TABELLE_T, "laeufe": C.TABELLE_LAEUFE, "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "system": platform.system()}


def rechne(aufgabe):
    szenario, schluessel = aufgabe
    welt = _welt(szenario)
    erg = V.simuliere(K.verfahren_zu(schluessel, szenario), welt, C.TABELLE_SEED)
    return szenario, schluessel, {
        "dyn": [round(float(x), 2) for x in erg.dyn],
        "fest": round(float(erg.fest.mean()), 2),
        "neustarts": round(float(erg.neustarts.mean()), 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prozesse", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--nur-gegenprobe", action="store_true")
    args = ap.parse_args()
    gegenprobe(args.prozesse)
    if args.nur_gegenprobe:
        return
    t0 = time.perf_counter()
    aufgaben = [(s, k) for s in C.SZENARIEN for k in K.schluessel_der_tabelle(s)]
    ergebnis = {s: {} for s in C.SZENARIEN}
    with ProcessPoolExecutor(max_workers=args.prozesse) as pool:
        for i, (s, k, e) in enumerate(pool.map(rechne, aufgaben, chunksize=2)):
            ergebnis[s][k] = e
            if i % 100 == 0:
                print(f"{i}/{len(aufgaben)} nach {time.perf_counter() - t0:.0f} s", flush=True)
    welten = {}
    for s in C.SZENARIEN:
        w = W.baue_welt(s, C.TABELLE_T, C.TABELLE_LAEUFE, C.TABELLE_SEED)
        srt = np.sort(w.theta, axis=2)
        welten[s] = {"wechsel_je_lauf": round(float(W.wechsel_der_besten(w).mean()), 2), "abstand_mittel": round(float((srt[:, :, -1] - srt[:, :, -2]).mean()), 4)}
    daten = {
        "meta": _meta() | {"seed": C.TABELLE_SEED},
        "welten": welten,
        "szenarien": {s: {k: ergebnis[s][k] for k in K.schluessel_der_tabelle(s)} for s in C.SZENARIEN},
    }
    (ROOT / C.TABELLE_DATEI).write_text(json.dumps(daten, separators=(",", ":")), encoding="utf-8")
    print(f"fertig: {len(aufgaben)} Zellen in {time.perf_counter() - t0:.0f} s, {(ROOT / C.TABELLE_DATEI).stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
