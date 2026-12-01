"""Génère un champ magnétique scalaire synthétique pour des essais sur banc."""

from math import cos, exp, isfinite, tau
from random import Random


def generer_champ_b(
    longueur: int,
    *,
    frequence_echantillonnage_hz: float = 100.0,
    fond_nt: float = 50_000.0,
    derive_nt: float = 0,
    impulsion_lente_nt: float = 1.0,
    perturbation_periodique_nt: float = 3.0,
    frequence_perturbation_hz: float = 7.0,
    phase_perturbation_rad: float = 0.0,
    bruit_nt_rms: float = 0.2,
    graine: int | None = 0,
) -> list[float]:
    """Renvoie exactement `longueur` échantillons de B en nanoteslas.

    L'échantillon i est pris à t = i / frequence_echantillonnage_hz.
    La dérive est l'écart entre le premier et le dernier échantillon.
    La bosse gaussienne est centrée dans la fenêtre et son écart-type
    vaut 12 % de sa durée. Le bruit est gaussien blanc par échantillon.
    Les valeurs par défaut sont des entrées arbitraires de test sur banc.
    Dans les essais avec bruit moteur, `frequence_perturbation_hz` désigne
    la fréquence de sa contribution sinusoïdale au champ.
    """
    if isinstance(longueur, bool) or not isinstance(longueur, int) or longueur < 0:
        raise ValueError("longueur doit être un entier positif ou nul")

    parametres = (
        frequence_echantillonnage_hz, fond_nt, derive_nt, impulsion_lente_nt,
        perturbation_periodique_nt, frequence_perturbation_hz,
        phase_perturbation_rad, bruit_nt_rms,
    )
    if not all(map(isfinite, parametres)):
        raise ValueError("les paramètres numériques doivent être finis")
    if frequence_echantillonnage_hz <= 0 or bruit_nt_rms < 0:
        raise ValueError("la cadence doit être positive et le bruit positif ou nul")
    if frequence_perturbation_hz < 0 or (
        perturbation_periodique_nt != 0
        and frequence_perturbation_hz >= frequence_echantillonnage_hz / 2
    ):
        raise ValueError("la fréquence de la perturbation doit être sous Nyquist")

    aleatoire = Random(graine)
    avance_phase = tau * (frequence_perturbation_hz / frequence_echantillonnage_hz)
    champ = []
    for i in range(longueur):
        position = i / (longueur - 1) - 0.5 if longueur > 1 else 0.0
        derive = derive_nt * position
        bosse = impulsion_lente_nt * exp(-0.5 * (position / 0.12) ** 2)
        perturbation = perturbation_periodique_nt * cos(
            avance_phase * i + phase_perturbation_rad
        ) if perturbation_periodique_nt else 0.0
        bruit = aleatoire.gauss(0.0, bruit_nt_rms)
        champ.append(fond_nt + derive + bosse + perturbation + bruit)
    return champ


if __name__ == "__main__":
    print(generer_champ_b(1000)[:5])
