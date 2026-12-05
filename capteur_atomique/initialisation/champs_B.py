"""Génération d'une carte synthétique de normes du champ, en nT."""

import argparse
import csv
from dataclasses import dataclass
import math
from pathlib import Path
from random import Random


@dataclass(frozen=True)
class Anomalie:
    amplitude_nt: float
    centre_s: float
    largeur_s: float  # Écart-type temporel de l'impulsion gaussienne.


def generer_champ(t_s, fond_nt=(0.0, 0.0, 50_000.0), anomalies=()):
    """Renvoie B de forme (nombre d'instants, 3) dans le repère du fond.

    Les anomalies sont des impulsions gaussiennes signées le long du fond,
    de sorte qu'une variation de quelques nT soit visible sur la norme.
    """
    t_s = list(map(float, t_s))
    fond = tuple(map(float, fond_nt))
    if not t_s or not all(map(math.isfinite, t_s)):
        raise ValueError("t_s doit contenir au moins une date finie")
    if len(fond) != 3 or not all(map(math.isfinite, fond)):
        raise ValueError("fond_nt doit contenir trois composantes finies")

    norme = math.hypot(*fond)
    anomalies = tuple(anomalies)
    for anomalie in anomalies:
        if not (all(map(math.isfinite, (anomalie.amplitude_nt, anomalie.centre_s,
                                       anomalie.largeur_s))) and anomalie.largeur_s > 0):
            raise ValueError("Paramètres d'anomalie finis et largeur positive requis")
    if not anomalies:
        return [fond] * len(t_s)
    if norme == 0:
        raise ValueError("Un fond non nul est requis pour orienter les anomalies")

    champ = []
    for t in t_s:
        variation = 0.0
        for anomalie in anomalies:
            distance = (t - anomalie.centre_s) / anomalie.largeur_s
            variation += anomalie.amplitude_nt * math.exp(-0.5 * distance * distance)
        champ.append(tuple(composante + variation * composante / norme for composante in fond))
    return champ


def tracer_bz(t_s, bz_nt, sortie):
    """Écrit un graphe SVG de Bz, en nT, en fonction du temps."""
    gauche, droite, haut, bas = 104, 796, 56, 326
    debut, fin = t_s[0], t_s[-1]
    minimum, maximum = min(bz_nt), max(bz_nt)
    marge = 0.1 * (maximum - minimum) if maximum > minimum else 0.5
    minimum -= marge
    maximum += marge

    points = " ".join(
        f"{gauche + (t - debut) / (fin - debut) * (droite - gauche):.2f},"
        f"{bas - (bz - minimum) / (maximum - minimum) * (bas - haut):.2f}"
        for t, bz in zip(t_s, bz_nt)
    )
    elements = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="820" height="390" viewBox="0 0 820 390">',
        '<title>Champ magnétique sur Oz en fonction du temps</title>',
        '<rect width="820" height="390" fill="white"/>',
        '<g font-family="sans-serif" font-size="13" fill="#192b3b">',
        '<text x="450" y="30" text-anchor="middle" font-size="19">Champ magnétique sur Oz</text>',
        '<text x="450" y="376" text-anchor="middle">Temps (s)</text>',
        '<text x="22" y="191" transform="rotate(-90 22 191)" text-anchor="middle">Bz (nT)</text>',
    ]
    precision = max(0, 1 - math.floor(math.log10((maximum - minimum) / 5)))
    for i in range(6):
        x = gauche + i * (droite - gauche) / 5
        y = bas - i * (bas - haut) / 5
        temps = debut + i * (fin - debut) / 5
        champ = minimum + i * (maximum - minimum) / 5
        elements.extend([
            f'<path d="M{x} {haut}V{bas} M{gauche} {y}H{droite}" stroke="#dbe4eb"/>',
            f'<text x="{x}" y="{bas + 20}" text-anchor="middle">{temps:.4g}</text>',
            f'<text x="{gauche - 9}" y="{y + 4}" text-anchor="end">{champ:.{precision}f}</text>',
        ])
    elements.extend([
        f'<path d="M{gauche} {haut}V{bas}H{droite}" fill="none" stroke="#516476"/>',
        f'<polyline points="{points}" fill="none" stroke="#1164a1" stroke-width="2"/>',
        '</g></svg>',
    ])
    Path(sortie).write_text("\n".join(elements), encoding="utf-8")


def generer_carte(largeur=64, hauteur=48, fond_nt=50_000.0, nombre=4,
                  amplitude_nt=3.0, sigma_px=2.5, graine=0, *, subdivisions=2):
    """Génère les triplets (x, y, B_nT) d'une carte à anomalies gaussiennes."""
    if largeur < 1 or hauteur < 1 or not 0 <= nombre <= largeur * hauteur:
        raise ValueError("Dimensions ou nombre d'anomalies incompatibles")
    if type(subdivisions) is not int or subdivisions < 1:
        raise ValueError("Le nombre de subdivisions doit être un entier positif")
    if not all(map(math.isfinite, (fond_nt, amplitude_nt, sigma_px))):
        raise ValueError("Le fond, l'amplitude et la largeur doivent être finis")
    if amplitude_nt < 0 or sigma_px <= 0 or fond_nt < nombre * amplitude_nt:
        raise ValueError("Largeur positive et fond suffisant pour les anomalies négatives requis")

    rng = Random(graine)
    anomalies = []
    for indice in rng.sample(range(largeur * hauteur), nombre):
        y, x = divmod(indice, largeur)
        amplitude = rng.choice((-1, 1)) * rng.uniform(0.5 * amplitude_nt, amplitude_nt)
        anomalies.append((x, y, amplitude))

    for iy in range((hauteur - 1) * subdivisions + 1):
        y = iy / subdivisions
        for ix in range((largeur - 1) * subdivisions + 1):
            x = ix / subdivisions
            perturbation = sum(
                amplitude * math.exp(-0.5 * (math.hypot(x - cx, y - cy) / sigma_px)**2)
                for cx, cy, amplitude in anomalies
            )
            yield x, y, fond_nt + perturbation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sortie", default="champ.csv")
    parser.add_argument("--temporel", action="store_true", help="Générer le profil 1D")
    carte = parser.add_argument_group("Carte 2D")
    carte.add_argument("--largeur", type=int, default=64)
    carte.add_argument("--hauteur", type=int, default=48)
    carte.add_argument("--fond-carte-nt", type=float, default=50_000.0)
    carte.add_argument("--nombre-anomalies", type=int, default=4)
    carte.add_argument("--amplitude-nt", type=float, default=3.0)
    carte.add_argument("--sigma-px", type=float, default=2.5)
    carte.add_argument("--graine", type=int, default=0)
    carte.add_argument("--subdivisions", type=int, default=2,
                       help="Intervalles par unité de grille sur chaque axe (défaut : 2)")
    parser.add_argument("--duree-s", type=float, default=60.0)
    parser.add_argument("--cadence-hz", type=float, default=200.0)
    parser.add_argument("--fond-nt", type=float, nargs=3, default=(0., 0., 50_000.))
    groupe = parser.add_mutually_exclusive_group()
    groupe.add_argument("--anomalie", type=float, metavar=("AMPLITUDE_NT", "CENTRE_S", "LARGEUR_S"),
                        nargs=3, action="append", help="Impulsion gaussienne, option répétable")
    groupe.add_argument("--sans-anomalie", action="store_true")
    args = parser.parse_args()
    if not args.temporel and args.anomalie is None:
        try:
            pixels = list(generer_carte(
                args.largeur, args.hauteur, args.fond_carte_nt,
                0 if args.sans_anomalie else args.nombre_anomalies,
                args.amplitude_nt, args.sigma_px, args.graine,
                subdivisions=args.subdivisions,
            ))
        except ValueError as erreur:
            parser.error(str(erreur))
        with open(args.sortie, "w", newline="", encoding="utf-8") as fichier:
            writer = csv.writer(fichier)
            writer.writerow(("x", "y", "B_nT"))
            writer.writerows(pixels)
        return
    if not all(map(math.isfinite, (args.duree_s, args.cadence_hz))) or min(args.duree_s, args.cadence_hz) <= 0:
        parser.error("La durée et la cadence doivent être finies et positives")
    t_s = [i / args.cadence_hz for i in range(math.floor(args.duree_s * args.cadence_hz) + 1)]
    if len(t_s) < 2:
        parser.error("La durée et la cadence doivent permettre au moins deux échantillons")
    anomalies = [Anomalie(*parametres) for parametres in args.anomalie or []]
    if not anomalies and not args.sans_anomalie:
        anomalies = [Anomalie(2.0, args.duree_s / 2, 1.5)]
    try:
        b = generer_champ(t_s, args.fond_nt, anomalies)
    except ValueError as erreur:
        parser.error(str(erreur))
    with open(args.sortie, "w", newline="", encoding="utf-8") as fichier:
        writer = csv.writer(fichier)
        writer.writerow(("t_s", "B_nT"))
        writer.writerows((t, math.hypot(*vecteur)) for t, vecteur in zip(t_s, b))
    chemin_csv = Path(args.sortie)
    chemin_graphe = chemin_csv.with_name(f"{chemin_csv.stem}_Bz.svg")
    tracer_bz(t_s, [vecteur[2] for vecteur in b], chemin_graphe)


if __name__ == "__main__":
    main()
