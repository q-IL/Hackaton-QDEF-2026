"""
trajectoire.py — Plan de vol du drone : positions du capteur dans le temps.

C'est le SEUL endroit où intervient le temps. On échantillonne la position du capteur
toutes les 1/fs secondes le long de lignes droites parallèles (serpentin).

Conventions : x = Est, y = Nord, z = Haut (m) ; cap en degrés, 0 = Nord, 90 = Est (sens horaire).
Pendant les demi-tours, on n'enregistre rien mais le temps avance (duree_demi_tour).

Deux sortes de positions :
    - x, y, z            : positions VRAIES du capteur → servent à calculer le champ (vérité) ;
    - x_mes, y_mes, z_mes : positions MESURÉES (GPS, altimètre) → ce que connaît l'équipe détection.
La hauteur vraie varie lentement autour de h (vent, suivi du relief imparfait) ;
les positions mesurées ajoutent les erreurs des instruments.
"""

import numpy as np
import pandas as pd


def bruit_lisse(t, sigma, tau, rng):
    """Bruit aléatoire LENT et LISSE : écart-type sigma, « mémoire » d'environ tau secondes.

    Méthode : on tire un bruit blanc sur une grille de temps régulière, on le lisse avec une
    gaussienne (écart-type tau/2), puis on lit la courbe obtenue aux instants t.
    Deux instants séparés de tau ont une corrélation ≈ 1/e ; la courbe n'a pas de sauts
    brusques (comme une vraie variation d'altitude). Les demi-tours sont naturellement pris
    en compte, puisque la courbe existe aussi pendant les sauts de temps.
    """
    t = np.asarray(t, dtype=float)
    if sigma == 0 or len(t) == 0:
        return np.zeros(len(t))
    if tau <= 0:                                   # pas de mémoire : bruit blanc
        return sigma * rng.normal(size=len(t))
    s = tau / 2                                    # largeur du lissage, en s
    dt = s / 10                                    # pas de la grille de calcul
    marge = 4 * s
    grille = np.arange(t.min() - marge, t.max() + marge + dt, dt)
    noyau_t = np.arange(-marge, marge + dt / 2, dt)
    noyau = np.exp(-noyau_t ** 2 / (2 * s ** 2))
    noyau /= np.sqrt(np.sum(noyau ** 2))           # pour que le résultat ait un écart-type de 1
    lisse = np.convolve(rng.normal(size=len(grille)), noyau, mode="same")
    return sigma * np.interp(t, grille, lisse)


def serpentin(zone=(0.0, 20.0, 0.0, 20.0), h=1.0, v=1.0, fs=250.0, espacement=1.0,
              direction="NS", duree_demi_tour=5.0, debord=0.0,
              sigma_h=0.0, tau_h=2.0, sigma_alti=0.0, biais_alti=0.0,
              sigma_xy=0.0, tau_xy=1.0, seed_vol=0):
    """Trajectoire en serpentin (allers-retours en lignes parallèles).

    Plan de vol :
        zone            : (xmin, xmax, ymin, ymax) en m, zone à couvrir
        h               : hauteur nominale du capteur au-dessus du sol, en m
        v               : vitesse le long des lignes, en m/s
        fs              : fréquence d'échantillonnage, en Hz
        espacement      : distance entre deux lignes, en m (de l'ordre de h)
        direction       : "NS" (lignes nord-sud) ou "EO" (lignes est-ouest)
        duree_demi_tour : temps sans mesure entre deux lignes, en s
        debord          : prolongement de chaque ligne au-delà de la zone, en m

    Incertitudes (toutes à 0 par défaut = vol parfait) :
        sigma_h, tau_h  : variation VRAIE de la hauteur (écart-type en m, mémoire en s)
        sigma_alti      : erreur aléatoire de l'altimètre, en m (bruit blanc)
        biais_alti      : erreur constante de l'altimètre, en m (ex. laser qui voit le haut de l'herbe)
        sigma_xy, tau_xy: erreur du positionnement horizontal (GPS), écart-type en m, mémoire en s
        seed_vol        : graine des tirages du vol (indépendante de celle du terrain)

    Retour : DataFrame avec t, x, y, z, x_mes, y_mes, z_mes, cap, ligne.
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
        morceaux.append(pd.DataFrame({"t": t0 + abscisse / v, "x": x, "y": y, "cap": cap, "ligne": k}))
        t0 += duree_ligne + duree_demi_tour

    tr = pd.concat(morceaux, ignore_index=True)
    t = tr["t"].to_numpy()

    # --- Incertitudes ---------------------------------------------------------
    rng = np.random.default_rng(seed_vol)
    z_vraie = h + bruit_lisse(t, sigma_h, tau_h, rng)
    if np.any(z_vraie <= 0.02):
        raise ValueError("La hauteur vraie descend sous 2 cm : sigma_h trop grand pour ce h.")
    erreur_x = bruit_lisse(t, sigma_xy, tau_xy, rng)
    erreur_y = bruit_lisse(t, sigma_xy, tau_xy, rng)
    erreur_alti = biais_alti + (sigma_alti * rng.normal(size=len(t)) if sigma_alti > 0 else 0.0)

    tr["z"] = z_vraie
    tr["x_mes"] = tr["x"] + erreur_x
    tr["y_mes"] = tr["y"] + erreur_y
    tr["z_mes"] = z_vraie + erreur_alti
    return tr[["t", "x", "y", "z", "x_mes", "y_mes", "z_mes", "cap", "ligne"]]