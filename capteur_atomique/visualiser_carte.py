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
        if {"x_mes", "y_mes"}.issubset(colonnes):
            mode, axe_x, axe_y = "trajectoire", "x_mes", "y_mes"
        elif {"x", "y"}.issubset(colonnes):
            mode, axe_x, axe_y = "grille", "x", "y"
        else:
            mode, axe_x, axe_y = "temps", "t_s", None
        if not {"B_nT", axe_x}.issubset(colonnes):
            raise ValueError("Colonnes attendues : x_mes,y_mes,B_nT, x,y,B_nT ou t_s,B_nT")
        for ligne in lecteur:
            try:
                x = float(ligne[axe_x])
                y = float(ligne[axe_y]) if axe_y else 0.0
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

    return cellules, mode


def visualiser_carte(entree, sortie="carte_B_bruite.svg"):
    """Trace B_nT sur une trajectoire, une grille ou une bande temporelle."""
    entree, sortie = Path(entree), Path(sortie)
    if entree.resolve() == sortie.resolve() or (sortie.exists() and entree.samefile(sortie)):
        raise ValueError("Le SVG doit être écrit dans un fichier distinct du CSV")

    return _ecrire_carte(*_lire_carte(entree), sortie)


def _ecrire_carte(cellules, mode, sortie, bornes=None, titre="Norme du champ magnétique"):
    titre = escape(titre)
    xs = sorted({x for x, _ in cellules})
    ys = sorted({y for _, y in cellules}, reverse=True)
    colonnes_x = {x: i for i, x in enumerate(xs)}
    lignes_y = {y: i for i, y in enumerate(ys)}
    minimum, maximum = bornes if bornes is not None else (min(cellules.values()), max(cellules.values()))
    ecart = maximum - minimum
    gauche, haut, largeur = 95, 55, 670
    hauteur = {"trajectoire": largeur, "grille": 330, "temps": 64}[mode]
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
    ]
    if mode == "trajectoire":
        # Le carré d'affichage utilise la même échelle métrique sur les deux axes.
        cote = 1.04 * (max(xs[-1] - xs[0], ys[0] - ys[-1]) or 1)
        xmin = (xs[0] + xs[-1] - cote) / 2
        ymax = (ys[0] + ys[-1] + cote) / 2

        def projeter(x, y):
            return gauche + (x - xmin) * largeur / cote, haut + (ymax - y) * hauteur / cote

    else:
        elements.append('<g shape-rendering="crispEdges">')
    for (x, y), champ in cellules.items():
        couleur = _couleur((champ - minimum) / ecart if ecart else 0.5)
        if mode == "trajectoire":
            px, py = projeter(x, y)
            elements.append(
                f'<circle cx="{px:.3f}" cy="{py:.3f}" r="0.9" fill="{couleur}">'
                f'<title>x={x:g} m, y={y:g} m · {champ:.12g} nT</title></circle>'
            )
            continue
        px = gauche + colonnes_x[x] * dx
        py = haut + lignes_y[y] * dy
        coord = f"x={x:g}, y={y:g}" if mode == "grille" else f"t={x:g} s"
        elements.append(
            f'<rect x="{px:.6f}" y="{py:.6f}" width="{dx:.6f}" height="{dy:.6f}" fill="{couleur}">'
            f'<title>{coord} · {champ:.12g} nT</title></rect>'
        )
    if mode != "trajectoire":
        elements.append('</g>')
    titre_x = {"trajectoire": "x_mes (m)", "grille": "x", "temps": "Temps (s)"}[mode]
    elements.append(f'<text x="{gauche + largeur / 2}" y="{bas + 52}" text-anchor="middle">{titre_x}</text>')
    if mode == "trajectoire":
        elements.append(f'<text x="18" y="{haut + hauteur / 2}" text-anchor="middle" '
                        f'transform="rotate(-90 18 {haut + hauteur / 2})">y_mes (m)</text>')
        centre_x, centre_y = xmin + cote / 2, ymax - cote / 2
        intervalle = cote / 6
        unite = 10 ** math.floor(math.log10(intervalle))
        pas = next(m * unite for m in (1, 2, 5, 10) if m * unite >= intervalle)
        for i in range(math.ceil(xmin / pas), math.floor((xmin + cote) / pas) + 1):
            valeur = i * pas
            px, _ = projeter(valeur, centre_y)
            elements.append(f'<text x="{px}" y="{bas + 20}" text-anchor="middle">{valeur:.6g}</text>')
        for i in range(math.ceil((ymax - cote) / pas), math.floor(ymax / pas) + 1):
            valeur = i * pas
            _, py = projeter(centre_x, valeur)
            elements.append(f'<text x="{gauche - 8}" y="{py + 4}" text-anchor="end">{valeur:.6g}</text>')
    else:
        for i in sorted({round(k * (len(xs) - 1) / 4) for k in range(5)}):
            px = gauche + (i + 0.5) * dx
            elements.append(f'<text x="{px}" y="{bas + 20}" text-anchor="middle">{xs[i]:.6g}</text>')
    if mode == "grille":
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
    parser = argparse.ArgumentParser(description="Compare la carte mesurée à une simulation sans bruit.")
    parser.add_argument("--entree", type=Path, default=Path("mesure.csv"), help="CSV de mesures")
    parser.add_argument("--champ", type=Path, default=Path("champ.csv"), help="Carte d'entrée du capteur")
    parser.add_argument("--sortie", type=Path, default=Path("carte_B_bruite.svg"))
    parser.add_argument("--sortie-sans-bruit", "--sortie-sans-grenaille",
                        type=Path, default=Path("carte_B_sans_bruit.svg"))
    ajouter_options_capteur(parser)
    args = parser.parse_args()
    try:
        sorties = (args.sortie, args.sortie_sans_bruit)
        if any(s.suffix.lower() != ".svg" for s in sorties):
            raise ValueError("Les fichiers de sortie doivent avoir l'extension .svg")
        for a, b in ((sorties[0], sorties[1]), *((s, e) for s in sorties for e in (args.entree, args.champ))):
            if a.resolve() == b.resolve() or (a.exists() and b.exists() and a.samefile(b)):
                raise ValueError("Les sorties doivent être distinctes entre elles et des entrées")
        bruitee, mode = _lire_carte(args.entree)
        with TemporaryDirectory() as dossier:
            reference = Path(dossier) / "sans_bruit.csv"
            simuler_csv(args.champ, reference, reglages_cli(args, grenaille=False, bruit_rose_pt=0))
            sans_bruit, mode_reference = _lire_carte(reference)
        if mode != mode_reference or bruitee.keys() != sans_bruit.keys():
            raise ValueError("Les mesures et la carte de départ doivent avoir les mêmes coordonnées")
        bornes = (min(min(bruitee.values()), min(sans_bruit.values())),
                  max(max(bruitee.values()), max(sans_bruit.values())))
        _ecrire_carte(bruitee, mode, sorties[0], bornes, "Champ mesuré avec bruit")
        _ecrire_carte(sans_bruit, mode, sorties[1], bornes, "Champ mesuré sans bruit")
    except (OSError, ValueError, csv.Error) as erreur:
        parser.error(str(erreur))


if __name__ == "__main__":
    main()
