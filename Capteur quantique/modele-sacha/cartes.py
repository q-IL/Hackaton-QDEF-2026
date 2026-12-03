"""Projection des lectures géoréférencées sur une grille Est–Nord."""

import math

import numpy as np


CANAUX = ("module_atomique_moins_reference_nT", "Bz_nv_moins_reference_nT", "couverture")
SIGNAUX = ("module_atomique_nT", "Bz_nv_nT")
COLONNES_POINTS = ("ligne", "t_s", "x_m", "y_m", "z_m", *SIGNAUX)
TYPE_OBJET = np.dtype([
    ("id", "<i4"), ("type", "S32"), ("mine", "?"),
    ("x", "<f8"), ("y", "<f8"), ("z", "<f8"),
])


def grille(zone, pas):
    xmin, xmax, ymin, ymax = map(float, zone)
    if not np.isfinite([*zone, pas]).all() or pas <= 0 or xmax <= xmin or ymax <= ymin:
        raise ValueError("La zone et le pas doivent définir une grille finie de taille positive.")
    # Les nœuds extrêmes coïncident avec les bords du terrain.
    nx = max(1, math.ceil((xmax - xmin) / pas - 1e-10))
    ny = max(1, math.ceil((ymax - ymin) / pas - 1e-10))
    return dict(zone=[xmin, xmax, ymin, ymax], largeur=nx + 1, hauteur=ny + 1,
                dx_m=(xmax - xmin) / nx, dy_m=(ymax - ymin) / ny)


def pixels_xy(x, y, geo):
    """Indices (colonne, ligne) du nœud le plus proche. La ligne 0 est au sud."""
    xmin, _, ymin, _ = geo["zone"]
    ix = np.floor((np.asarray(x) - xmin) / geo["dx_m"] + 0.5).astype(np.intp)
    iy = np.floor((np.asarray(y) - ymin) / geo["dy_m"] + 0.5).astype(np.intp)
    return np.clip(ix, 0, geo["largeur"] - 1), np.clip(iy, 0, geo["hauteur"] - 1)


def carte_striee(mesures, references_nt, geo):
    """Moyenne en nT des lectures dans chaque pixel visité et masque de couverture."""
    x, y, atomique, nv = mesures[["x_m", "y_m", *SIGNAUX]].to_numpy(dtype=float).T
    if not np.isfinite([x, y, atomique, nv]).all() or not np.isfinite(references_nt).all():
        raise ValueError("Coordonnées, mesures ou références non finies.")
    xmin, xmax, ymin, ymax = geo["zone"]
    marge = min(geo["dx_m"], geo["dy_m"]) * 1e-7  # arrondis aux extrémités du serpentin
    dedans = (x >= xmin - marge) & (x <= xmax + marge) & (y >= ymin - marge) & (y <= ymax + marge)
    if not dedans.any():
        raise ValueError("Aucune mesure dans la zone de la carte.")
    ix, iy = pixels_xy(x[dedans], y[dedans], geo)
    hauteur, largeur = geo["hauteur"], geo["largeur"]
    indices = iy * largeur + ix
    nombre = np.bincount(indices, minlength=hauteur * largeur)
    visites = nombre > 0
    image = np.zeros((len(CANAUX), hauteur * largeur), dtype=np.float32)
    for canal, (signal, reference) in enumerate(zip((atomique, nv), references_nt)):
        somme = np.bincount(indices, weights=signal[dedans] - reference, minlength=nombre.size)
        image[canal, visites] = somme[visites] / nombre[visites]
    image[2] = visites
    return image.reshape(len(CANAUX), hauteur, largeur)


def table_objets(annotations):
    objets = np.empty(len(annotations), dtype=TYPE_OBJET)
    for nom in TYPE_OBJET.names:
        objets[nom] = annotations[nom].to_numpy()
    return objets
