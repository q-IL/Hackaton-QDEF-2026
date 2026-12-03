"""Génère un signal oscillant amorti fictif, en unités arbitraires."""

import argparse
import csv
import math


RAIE_TEST_HZ = 26_706_000.0
REFERENCE_TEST_HZ = RAIE_TEST_HZ - 17.0


def generer_signal(fs_hz=1024, duree_s=1.0, frequence_hz=137.0, relaxation_s=0.25):
    """Renvoie les couples temps–signal d'un signal de test."""
    if not all(map(math.isfinite, (fs_hz, duree_s, frequence_hz, relaxation_s))):
        raise ValueError("Les paramètres doivent être finis")
    if min(fs_hz, duree_s, relaxation_s) <= 0 or not 0 < frequence_hz < fs_hz / 2:
        raise ValueError("Durées et fréquence invalides pour la cadence choisie")
    nombre = round(fs_hz * duree_s)
    if nombre < 4:
        raise ValueError("Il faut au moins quatre échantillons")
    for i in range(nombre):
        t = i / fs_hz
        signal = math.exp(-t / relaxation_s) * math.cos(math.tau * frequence_hz * t)
        yield t, signal


def generer_iq(frequence_hz=RAIE_TEST_HZ, reference_hz=REFERENCE_TEST_HZ, *,
               relaxation_s=0.25, cadence_hz=1024, duree_s=1.0,
               amplitude=1.0, raies_secondaires=()):
    """Génère le signal amorti directement en bande de base complexe."""
    if not math.isfinite(reference_hz) or reference_hz <= 0:
        raise ValueError("La fréquence de référence doit être finie et positive")
    raies = [(frequence_hz, amplitude), *raies_secondaires]
    if any(not all(map(math.isfinite, (frequence, amplitude))) or frequence <= 0 or amplitude < 0
           for frequence, amplitude in raies):
        raise ValueError("Les raies doivent avoir une fréquence positive et une amplitude positive ou nulle")
    decalages = [(math.tau * (frequence - reference_hz), amplitude) for frequence, amplitude in raies]
    if cadence_hz < 4 or any(abs(omega) >= math.pi * cadence_hz for omega, _ in decalages):
        raise ValueError("Le décalage doit rester sous la fréquence de Nyquist")
    if not math.isfinite(relaxation_s) or relaxation_s <= 0:
        raise ValueError("Le temps de décroissance doit être fini et positif")
    if not math.isfinite(duree_s) or duree_s <= 0 or round(cadence_hz * duree_s) < 4:
        raise ValueError("La durée doit permettre au moins quatre échantillons")
    for i in range(round(cadence_hz * duree_s)):
        t = i / cadence_hz
        enveloppe = math.exp(-t / relaxation_s)
        i_signal = sum(a * math.cos(omega * t) for omega, a in decalages)
        q_signal = sum(a * math.sin(omega * t) for omega, a in decalages)
        yield t, enveloppe * i_signal, enveloppe * q_signal, reference_hz


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sortie", default="signal.csv")
    parser.add_argument("--frequence-hz", type=float, default=RAIE_TEST_HZ)
    parser.add_argument("--reference-hz", type=float, default=REFERENCE_TEST_HZ)
    parser.add_argument("--relaxation-s", type=float, default=0.25)
    parser.add_argument("--cadence-hz", type=int, default=1024)
    parser.add_argument("--duree-s", type=float, default=1.0)
    parser.add_argument("--amplitude", type=float, default=1.0, help="Amplitude de la raie principale")
    parser.add_argument("--raie-secondaire", type=float, nargs=2, action="append", default=[],
                        metavar=("FREQUENCE_HZ", "AMPLITUDE_RELATIVE"))
    args = parser.parse_args()
    try:
        signal = list(generer_iq(args.frequence_hz, args.reference_hz,
                                 relaxation_s=args.relaxation_s, cadence_hz=args.cadence_hz,
                                 duree_s=args.duree_s, amplitude=args.amplitude,
                                 raies_secondaires=args.raie_secondaire))
        with open(args.sortie, "w", newline="", encoding="utf-8") as fichier:
            auteur = csv.writer(fichier, lineterminator="\n")
            auteur.writerow(("t_s", "I_ua", "Q_ua", "reference_hz"))
            auteur.writerows(signal)
    except (OSError, ValueError) as erreur:
        parser.error(str(erreur))


if __name__ == "__main__":
    main()
