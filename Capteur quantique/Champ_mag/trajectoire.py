"""
trajectoire.py — Plan de vol du drone : positions du capteur dans le temps.

C'est le SEUL endroit où intervient le temps. On échantillonne la position du capteur
toutes les 1/fs secondes le long de lignes droites parallèles (serpentin).

Conventions : x = Est, y = Nord, z = Haut (m) ; cap en degrés, 0 = Nord, 90 = Est (sens horaire).
Pendant les demi-tours, on n'enregistre rien mais le temps avance (duree_demi_tour).
"""

import numpy as np
import pandas as pd


def serpentin(zone=(0.0, 20.0, 0.0, 20.0), h=1.0, v=1.0, fs=250.0, espacement=1.0,
              direction="NS", duree_demi_tour=5.0, debord=0.0):
    """Trajectoire en serpentin (allers-retours en lignes parallèles).

    zone            : (xmin, xmax, ymin, ymax) en m, zone à couvrir
    h               : hauteur du capteur au-dessus du sol, en m (constante)
    v               : vitesse le long des lignes, en m/s
    fs              : fréquence d'échantillonnage, en Hz
    espacement      : distance entre deux lignes, en m (de l'ordre de h)
    direction       : "NS" (lignes nord-sud) ou "EO" (lignes est-ouest)
    duree_demi_tour : temps sans mesure entre deux lignes, en s
    debord          : prolongement de chaque ligne au-delà de la zone, en m

    Retour : DataFrame avec les colonnes t, x, y, z, cap, ligne.
    La série a un saut de temps entre deux lignes : traiter les données ligne par ligne.
    """
    if direction not in ("NS", "EO"):
        raise ValueError("direction doit valoir 'NS' ou 'EO'")
    xmin, xmax, ymin, ymax = zone
    pas = v / fs                                   # distance entre deux mesures, en m

    if direction == "NS":
        positions_lignes = np.arange(xmin, xmax + 1e-9, espacement)   # x de chaque ligne
        debut, fin = ymin - debord, ymax + debord                     # le long de y
    else:
        positions_lignes = np.arange(ymin, ymax + 1e-9, espacement)   # y de chaque ligne
        debut, fin = xmin - debord, xmax + debord                     # le long de x

    abscisse = np.arange(0.0, fin - debut + 1e-9, pas)                # distance parcourue sur une ligne
    duree_ligne = abscisse[-1] / v

    morceaux = []
    t0 = 0.0
    for k, position in enumerate(positions_lignes):
        aller = (k % 2 == 0)                                          # une ligne sur deux dans l'autre sens
        le_long = debut + abscisse if aller else fin - abscisse
        if direction == "NS":
            x, y = np.full_like(abscisse, position), le_long
            cap = 0.0 if aller else 180.0
        else:
            x, y = le_long, np.full_like(abscisse, position)
            cap = 90.0 if aller else 270.0
        morceaux.append(pd.DataFrame({
            "t": t0 + abscisse / v, "x": x, "y": y, "z": np.full_like(abscisse, h),
            "cap": cap, "ligne": k,
        }))
        t0 += duree_ligne + duree_demi_tour

    return pd.concat(morceaux, ignore_index=True)