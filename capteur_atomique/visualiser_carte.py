"""Carte de couleurs SVG pour un CSV de normes magnétiques."""

import argparse
import csv
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.sax.saxutils import escape

from magnetometre import ajouter_options_capteur, reglages_cli, simuler_csv


_PALETTE = ((68, 1, 84), (59, 82, 139), (33, 145, 140), (94, 201, 98), (253, 231, 37))


def _couleur(fraction):
    position = fraction * (len(_PALETTE) - 1)
    indice = min(int(position), len(_PALETTE) - 2)
    poids = position - indice
    rgb = [round(a + poids * (b - a)) for a, b in zip(_PALETTE[indice], _PALETTE[indice + 1])]
    return "#" + "".join(f"{canal:02x}" for canal in rgb)


def _lire_carte(entree):
    cellules = {}
    with entree.open(newline="", encoding="utf-8-sig") as fichier:
        lecteur = csv.DictReader(fichier)
        colonnes = set(lecteur.fieldnames or ())
        carte_2d = {"x", "y"}.issubset(colonnes)
        axe_x = "x" if carte_2d else "t_s"
        if not {"B_nT", axe_x}.issubset(colonnes):
            raise ValueError("Colonnes attendues : x,y,B_nT ou t_s,B_nT")
        for ligne in lecteur:
            try:
                x = float(ligne[axe_x])
                y = float(ligne["y"]) if carte_2d else 0.0
                champ = float(ligne["B_nT"])
            except (ValueError, TypeError):
                raise ValueError(f"Ligne {lecteur.line_num} : valeur numérique attendue") from None
            if not all(map(math.isfinite, (x, y, champ))) or champ < 0:
                raise ValueError(f"Ligne {lecteur.line_num} : coordonnées ou norme invalides")
            if (x, y) in cellules:
                raise ValueError(f"Ligne {lecteur.line_num} : coordonnées dupliquées")
            cellules[x, y] = champ
    if not cellules:
        raise ValueError("La carte doit contenir au moins une mesure")

    return cellules, carte_2d


def visualiser_carte(entree, sortie="carte_B_bruite.svg"):
    """Trace B_nT sur une grille x,y ou, pour l'exemple 1D, en bande selon t_s."""
    entree, sortie = Path(entree), Path(sortie)
    if entree.resolve() == sortie.resolve() or (sortie.exists() and entree.samefile(sortie)):
        raise ValueError("Le SVG doit être écrit dans un fichier distinct du CSV")

    return _ecrire_carte(*_lire_carte(entree), sortie)


def _ecrire_carte(cellules, carte_2d, sortie, bornes=None, titre="Norme du champ magnétique"):
    titre = escape(titre)
    xs = sorted({x for x, _ in cellules})
    ys = sorted({y for _, y in cellules}, reverse=True)
    colonnes_x = {x: i for i, x in enumerate(xs)}
    lignes_y = {y: i for i, y in enumerate(ys)}
    minimum, maximum = bornes if bornes is not None else (min(cellules.values()), max(cellules.values()))
    ecart = maximum - minimum
    gauche, haut, largeur = 95, 55, 670
    hauteur = 330 if carte_2d else 64
    bas = haut + hauteur
    dx, dy = largeur / len(xs), hauteur / len(ys)
    legende_x = gauche + largeur + 28

    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="{bas + 76}" '
        f'viewBox="0 0 1000 {bas + 76}">',
        f'<title>{titre}</title>',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="sans-serif" font-size="13" fill="#192b3b">',
        f'<text x="95" y="33" font-size="21">{titre}</text>',
        f'<rect x="{gauche}" y="{haut}" width="{largeur}" height="{hauteur}" fill="#e5e9ef"/>',
        '<g shape-rendering="crispEdges">',
    ]
    for (x, y), champ in cellules.items():
        px = gauche + colonnes_x[x] * dx
        py = haut + lignes_y[y] * dy
        couleur = _couleur((champ - minimum) / ecart if ecart else 0.5)
        coord = f"x={x:g}, y={y:g}" if carte_2d else f"t={x:g} s"
        elements.append(
            f'<rect x="{px:.6f}" y="{py:.6f}" width="{dx:.6f}" height="{dy:.6f}" fill="{couleur}">'
            f'<title>{coord} · {champ:.12g} nT</title></rect>'
        )
    elements.append('</g>')
    titre_x = "x" if carte_2d else "Temps (s)"
    elements.append(f'<text x="{gauche + largeur / 2}" y="{bas + 52}" text-anchor="middle">{titre_x}</text>')
    for i in sorted({round(k * (len(xs) - 1) / 4) for k in range(5)}):
        px = gauche + (i + 0.5) * dx
        elements.append(f'<text x="{px}" y="{bas + 20}" text-anchor="middle">{xs[i]:.6g}</text>')
    if carte_2d:
        elements.append(f'<text x="18" y="{haut + hauteur / 2}">y</text>')
        for i in sorted({round(k * (len(ys) - 1) / 4) for k in range(5)}):
            py = haut + (i + 0.5) * dy
            elements.append(f'<text x="{gauche - 8}" y="{py + 4}" text-anchor="end">{ys[i]:.6g}</text>')

    elements.append(f'<text x="{legende_x}" y="{haut - 10}">B (nT)</text>')
    for i in range(64):
        couleur = _couleur(1 - i / 63 if ecart else 0.5)
        elements.append(
            f'<rect x="{legende_x}" y="{haut + i * hauteur / 64}" width="16" '
            f'height="{hauteur / 64}" fill="{couleur}" shape-rendering="crispEdges"/>'
        )
    graduations = (0, 0.5, 1) if ecart else (0.5,)
    for fraction in graduations:
        y = haut + fraction * hauteur
        valeur = maximum - fraction * ecart
        elements.append(f'<text x="{legende_x + 23}" y="{y + 4}">{valeur:.15g}</text>')
    elements.append('</g></svg>')
    sortie.write_text("\n".join(elements), encoding="utf-8")
    return sortie


def main():
    parser = argparse.ArgumentParser(description="Compare la carte mesurée à une simulation sans grenaille.")
    parser.add_argument("--entree", type=Path, default=Path("mesure.csv"), help="CSV de mesures")
    parser.add_argument("--champ", type=Path, default=Path("champ.csv"), help="Carte d'entrée du capteur")
    parser.add_argument("--sortie", type=Path, default=Path("carte_B_bruite.svg"))
    parser.add_argument("--sortie-sans-grenaille", type=Path, default=Path("carte_B_sans_bruit.svg"))
    ajouter_options_capteur(parser)
    args = parser.parse_args()
    try:
        sorties = (args.sortie, args.sortie_sans_grenaille)
        if any(s.suffix.lower() != ".svg" for s in sorties):
            raise ValueError("Les fichiers de sortie doivent avoir l'extension .svg")
        for a, b in ((sorties[0], sorties[1]), *((s, e) for s in sorties for e in (args.entree, args.champ))):
            if a.resolve() == b.resolve() or (a.exists() and b.exists() and a.samefile(b)):
                raise ValueError("Les sorties doivent être distinctes entre elles et des entrées")
        bruitee, carte_2d = _lire_carte(args.entree)
        with TemporaryDirectory() as dossier:
            reference = Path(dossier) / "sans_grenaille.csv"
            simuler_csv(args.champ, reference, reglages_cli(args, grenaille=False))
            sans_grenaille, reference_2d = _lire_carte(reference)
        if carte_2d != reference_2d or bruitee.keys() != sans_grenaille.keys():
            raise ValueError("Les mesures et la carte de départ doivent avoir les mêmes coordonnées")
        bornes = (min(min(bruitee.values()), min(sans_grenaille.values())),
                  max(max(bruitee.values()), max(sans_grenaille.values())))
        _ecrire_carte(bruitee, carte_2d, sorties[0], bornes, "Champ mesuré avec grenaille")
        _ecrire_carte(sans_grenaille, carte_2d, sorties[1], bornes, "Champ mesuré sans grenaille")
    except (OSError, ValueError, csv.Error) as erreur:
        parser.error(str(erreur))


if __name__ == "__main__":
    main()
