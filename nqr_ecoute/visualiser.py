"""Affiche le signal fictif et son spectre dans un fichier SVG."""

import argparse
import csv
from itertools import groupby
import math
from pathlib import Path


def _lire(chemin, abscisse, ordonnee, *, autre_ordonnee=None):
    with chemin.open(newline="", encoding="utf-8-sig") as fichier:
        lecteur = csv.DictReader(fichier)
        if autre_ordonnee in (lecteur.fieldnames or ()):
            ordonnee = autre_ordonnee
        if not {abscisse, ordonnee}.issubset(lecteur.fieldnames or ()):
            raise ValueError(f"{chemin.name} doit contenir {abscisse} et {ordonnee}")
        points = [(float(r[abscisse]), float(r[ordonnee])) for r in lecteur]
    if not points or any(not all(map(math.isfinite, p)) for p in points):
        raise ValueError(f"{chemin.name} doit contenir des mesures finies")
    return points, ordonnee


def _graphe(points, haut, titre, axe_x, *, reference=(), bornes_x=None, format_x=".4g"):
    xs, ys = zip(*points, *reference)
    xmin, xmax = bornes_x if bornes_x is not None else (min(xs), max(xs))
    ymin, ymax = min(0, min(ys)), max(0, max(ys))
    if xmin == xmax:
        xmin, xmax = xmin - 0.5, xmax + 0.5
    if ymin == ymax:
        ymin, ymax = ymin - 0.5, ymax + 0.5
    gauche, droite, hauteur = 72, 794, 145
    bas = haut + hauteur

    def projeter(x, y):
        return (gauche + (x - xmin) / (xmax - xmin) * (droite - gauche),
                bas - (y - ymin) / (ymax - ymin) * hauteur)

    def tracer(serie, couleur):
        if len(serie) > 2 * (droite - gauche):
            # Conserver les extrêmes dans chaque colonne pour garder les pics fins.
            pixels = groupby(serie, key=lambda point: int(projeter(*point)[0]))
            visibles = []
            for _, groupe in pixels:
                colonne = list(groupe)
                minimum = min(colonne, key=lambda point: point[1])
                maximum = max(colonne, key=lambda point: point[1])
                visibles.extend(sorted({minimum, maximum}))
            serie = visibles
        trace = " ".join(f"{px:.2f},{py:.2f}" for px, py in (projeter(x, y) for x, y in serie))
        return f'<polyline points="{trace}" fill="none" stroke="{couleur}" stroke-width="1.5"/>'
    elements = [
        f'<text x="{gauche}" y="{haut-14}" font-size="17">{titre}</text>',
        f'<path d="M{gauche} {haut}V{bas}H{droite}" fill="none" stroke="#718496"/>',
        f'<text x="433" y="{bas+44}" text-anchor="middle">{axe_x}</text>',
    ]
    elements.append(tracer(points, "#12679b"))
    if reference:
        elements.extend([
            tracer(reference, "#a24714"),
            f'<text x="605" y="{haut-14}" fill="#12679b">Avec bruit</text>',
            f'<text x="698" y="{haut-14}" fill="#a24714">Sans bruit</text>',
        ])
    for i in range(5):
        x = gauche + i * (droite - gauche) / 4
        valeur = xmin + i * (xmax - xmin) / 4
        graduation = format(valeur, format_x)
        if format_x.endswith("f"):
            graduation = graduation.rstrip("0").rstrip(".")
        graduation = graduation.replace(".", ",")
        elements.append(f'<text x="{x}" y="{bas+17}" text-anchor="middle">{graduation}</text>')
    for i in range(3):
        y = bas - i * hauteur / 2
        valeur = ymin + i * (ymax - ymin) / 2
        elements.append(f'<text x="{gauche-8}" y="{y+4}" text-anchor="end">{valeur:.3g}</text>')
    return elements


def visualiser(signal, spectre, sortie, *, spectre_reference=None, zoom_hz=None,
               frequence_absolue=False, plage_mhz=None):
    signal, spectre, sortie = map(Path, (signal, spectre, sortie))
    entrees = [spectre] if frequence_absolue else [signal, spectre]
    if spectre_reference is not None:
        entrees.append(Path(spectre_reference))
    if any(sortie.resolve() == p.resolve() or (sortie.exists() and p.samefile(sortie))
           for p in entrees):
        raise ValueError("Choisir un fichier différent pour le SVG")
    axe = "frequence_signal_hz" if frequence_absolue else "frequence_relative_hz"
    frequences, _ = _lire(spectre, axe, "amplitude_ua")
    reference = []
    if spectre_reference is not None:
        reference, _ = _lire(entrees[-1], axe, "amplitude_ua")
        if [f for f, _ in reference] != [f for f, _ in frequences]:
            raise ValueError("Les deux spectres doivent partager les mêmes fréquences")
    bornes_x = None
    if plage_mhz is not None:
        debut, fin = plage_mhz
        if (not frequence_absolue or zoom_hz is not None
                or not all(map(math.isfinite, plage_mhz)) or not 0 <= debut < fin):
            raise ValueError("La plage MHz doit être croissante et utilisée seule en fréquence absolue")
        bornes_x = (debut * 1e6, fin * 1e6)
    elif zoom_hz is not None:
        if not math.isfinite(zoom_hz) or zoom_hz <= 0:
            raise ValueError("Le zoom doit être fini et positif")
        centre = max(reference or frequences, key=lambda point: point[1])[0] if frequence_absolue else 0.0
        bornes_x = (centre - zoom_hz, centre + zoom_hz)
    if bornes_x is not None:
        frequences = [(f, a) for f, a in frequences if bornes_x[0] <= f <= bornes_x[1]]
        reference = [(f, a) for f, a in reference if bornes_x[0] <= f <= bornes_x[1]]
        if len(frequences) < 2:
            raise ValueError("La plage affichée contient moins de deux points du spectre")
    if frequence_absolue:
        frequences = [(f / 1e6, a) for f, a in frequences]
        reference = [(f / 1e6, a) for f, a in reference]
        if bornes_x is not None:
            bornes_x = tuple(f / 1e6 for f in bornes_x)
        graphiques = _graphe(frequences, 48, "Spectre de réception (u.a.)", "Fréquence (MHz)",
                             reference=reference, bornes_x=bornes_x, format_x=".8f")
        hauteur = 260
    else:
        temps, voie = _lire(signal, "t_s", "signal_ua", autre_ordonnee="I_ua")
        titre_signal = ("Oscillation amortie sans bruit (u.a.)" if voie == "I_ua"
                        else "Signal d’entrée (u.a.)")
        graphiques = _graphe(temps, 48, titre_signal, "Temps (s)")
        graphiques += _graphe(frequences, 285, "Spectre démodulé (u.a.)", "Δf = f_raie − f_ref (Hz)",
                              reference=reference, bornes_x=bornes_x)
        hauteur = 495
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="830" height="{hauteur}" viewBox="0 0 830 {hauteur}">',
        '<title>Spectre de la maquette d’écoute NQR</title>',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="sans-serif" font-size="13" fill="#192b3b">',
        *graphiques,
        '</g></svg>',
    ]
    sortie.write_text("\n".join(elements), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signal", default="signal.csv")
    parser.add_argument("--spectre", default="spectre_non_bruite.csv")
    parser.add_argument("--spectre-reference", help="CSV du spectre sans bruit")
    plage = parser.add_mutually_exclusive_group()
    plage.add_argument("--zoom-hz", type=float, help="Demi-largeur en Hz, autour du pic en mode absolu")
    plage.add_argument("--plage-mhz", type=float, nargs=2, metavar=("MIN", "MAX"),
                       help="Bornes de l’axe en MHz pour le mode absolu")
    parser.add_argument("--frequence-absolue", action="store_true",
                        help="Affiche uniquement le spectre, en MHz")
    parser.add_argument("--sortie", default="ecoute_delta_f.svg")
    args = parser.parse_args()
    try:
        visualiser(args.signal, args.spectre, args.sortie,
                   spectre_reference=args.spectre_reference, zoom_hz=args.zoom_hz,
                   frequence_absolue=args.frequence_absolue,
                   plage_mhz=args.plage_mhz)
    except (OSError, ValueError, TypeError, csv.Error) as erreur:
        parser.error(str(erreur))


if __name__ == "__main__":
    main()
