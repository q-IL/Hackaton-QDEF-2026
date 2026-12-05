"""Démodule un signal fictif en I/Q et exporte son spectre d'écoute."""

import argparse
import cmath
import csv
import math
from pathlib import Path
from random import Random


def _fft(valeurs):
    """Transformée radix 2 pour les acquisitions de grande taille."""
    taille = len(valeurs)
    if taille == 1:
        return valeurs
    pairs = _fft(valeurs[::2])
    impairs = _fft(valeurs[1::2])
    rotations = [v * cmath.exp(-1j * math.tau * k / taille) for k, v in enumerate(impairs)]
    return [a + b for a, b in zip(pairs, rotations)] + [a - b for a, b in zip(pairs, rotations)]


def spectre_ecoute(temps_s, signal, reference_hz=120.0, demi_bande_hz=40.0, *,
                   bande_de_base=False, bruit_blanc_rms=0.0, graine=0):
    """Renvoie les fréquences relatives à la référence et les amplitudes."""
    n = len(temps_s)
    if (n < 4 or len(signal) != n or not all(map(math.isfinite, temps_s))
            or not all(map(cmath.isfinite, signal))):
        raise ValueError("Il faut au moins quatre couples temps–signal finis")
    dt = (temps_s[-1] - temps_s[0]) / (n - 1)
    if dt <= 0 or any(not math.isclose(b - a, dt, rel_tol=1e-6) for a, b in zip(temps_s, temps_s[1:])):
        raise ValueError("Le récepteur attend une cadence d'échantillonnage régulière")
    nyquist = 1 / (2 * dt)
    if not math.isfinite(reference_hz) or not math.isfinite(demi_bande_hz):
        raise ValueError("La fréquence de référence et la bande doivent être finies")
    bande_max = min(reference_hz, nyquist if bande_de_base else nyquist - reference_hz)
    if not 0 < demi_bande_hz < bande_max:
        raise ValueError("La bande d'écoute doit rester entre zéro et Nyquist")
    if not math.isfinite(bruit_blanc_rms) or bruit_blanc_rms < 0:
        raise ValueError("L'écart-type du bruit doit être fini et positif ou nul")
    fenetre = [(1 - math.cos(math.tau * i / n)) / 2 for i in range(n)]
    if bande_de_base:
        iq = signal
    else:
        iq = [
            2 * valeur * cmath.exp(-1j * math.tau * reference_hz * (t - temps_s[0]))
            for t, valeur in zip(temps_s, signal)
        ]
    if bruit_blanc_rms:
        rng = Random(graine)
        iq = [v + complex(rng.gauss(0, bruit_blanc_rms), rng.gauss(0, bruit_blanc_rms))
              for v in iq]
    iq = [valeur * poids for valeur, poids in zip(iq, fenetre)]
    df = 1 / (n * dt)
    dernier_bin = math.floor(demi_bande_hz / df)
    echelle = sum(fenetre)
    indices = range(-dernier_bin, dernier_bin + 1)
    if n & (n - 1) == 0:
        spectre = _fft(iq)
        return [(k * df, abs(spectre[k]) / echelle) for k in indices]
    return [
        (k * df, abs(sum(v * cmath.exp(-1j * math.tau * k * i / n)
                         for i, v in enumerate(iq))) / echelle)
        for k in indices
    ]


def _ecrire_spectre(sortie, spectre, reference_hz, maximum=1.0):
    with sortie.open("w", newline="", encoding="utf-8") as fichier:
        auteur = csv.writer(fichier, lineterminator="\n")
        auteur.writerow(("frequence_relative_hz", "frequence_signal_hz", "amplitude_ua"))
        auteur.writerows((f, f + reference_hz, amplitude / maximum) for f, amplitude in spectre)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entree", default="signal.csv")
    parser.add_argument("--sortie", default="spectre_non_bruite.csv")
    parser.add_argument("--sortie-reference", type=Path,
                        help="Exporte aussi le spectre sans bruit, avec une normalisation commune de 0 à 1")
    parser.add_argument("--reference-hz", type=float, help="Référence du CSV I/Q ou de l'entrée réelle")
    parser.add_argument("--demi-bande-hz", type=float, default=40.0)
    parser.add_argument("--bruit-blanc-rms", type=float, default=0.0,
                        help="Écart-type du bruit par voie I ou Q, en unités du signal")
    parser.add_argument("--graine", type=int, default=0)
    args = parser.parse_args()
    entree, sortie = Path(args.entree), Path(args.sortie)
    try:
        chemins = (entree, sortie) if args.sortie_reference is None else (entree, sortie, args.sortie_reference)
        for i, chemin in enumerate(chemins):
            for autre in chemins[:i]:
                if (chemin.resolve() == autre.resolve()
                        or (chemin.exists() and autre.exists() and chemin.samefile(autre))):
                    raise ValueError("Le signal et les spectres doivent être dans des fichiers distincts")
        with entree.open(newline="", encoding="utf-8-sig") as fichier:
            lecteur = csv.DictReader(fichier)
            colonnes = set(lecteur.fieldnames or ())
            bande_de_base = {"t_s", "I_ua", "Q_ua", "reference_hz"}.issubset(colonnes)
            if bande_de_base:
                lignes = list(lecteur)
                references = {float(r["reference_hz"]) for r in lignes}
                if len(references) != 1:
                    raise ValueError("Le signal I/Q doit avoir une seule référence")
                reference = references.pop()
                if args.reference_hz is not None and args.reference_hz != reference:
                    raise ValueError("La référence demandée diffère de celle du signal I/Q")
                points = [(float(r["t_s"]), complex(float(r["I_ua"]), float(r["Q_ua"])))
                          for r in lignes]
            else:
                if not {"t_s", "signal_ua"}.issubset(colonnes):
                    raise ValueError("Colonnes attendues : t_s,I_ua,Q_ua,reference_hz ou t_s,signal_ua")
                reference = 120.0 if args.reference_hz is None else args.reference_hz
                points = [(float(r["t_s"]), float(r["signal_ua"])) for r in lecteur]
        temps, signal = map(list, zip(*points)) if points else ([], [])
        spectre = spectre_ecoute(temps, signal, reference, args.demi_bande_hz,
                                 bande_de_base=bande_de_base, bruit_blanc_rms=args.bruit_blanc_rms,
                                 graine=args.graine)
        if args.sortie_reference is None:
            _ecrire_spectre(sortie, spectre, reference)
        else:
            sans_bruit = spectre_ecoute(temps, signal, reference, args.demi_bande_hz,
                                        bande_de_base=bande_de_base)
            maximum = max(max(a for _, a in spectre), max(a for _, a in sans_bruit)) or 1.0
            _ecrire_spectre(sortie, spectre, reference, maximum)
            _ecrire_spectre(args.sortie_reference, sans_bruit, reference, maximum)
    except (OSError, ValueError, TypeError, csv.Error) as erreur:
        parser.error(str(erreur))


if __name__ == "__main__":
    main()
