"""Magnétomètre fluxgate triaxial. Entrée et sortie en teslas, temps en secondes."""
import math
import random


def init_fluxgate(b_pink=3.5e-12, f_min=1e-4, f_max=20., n_poles=12, seed=None):
    """Initialise les pôles du bruit rose à l'équilibre et la dérive à zéro."""
    if not (0 < f_min < f_max and isinstance(n_poles, int) and n_poles >= 2 and b_pink >= 0):
        raise ValueError("Il faut 0 < f_min < f_max, au moins deux pôles et b_pink >= 0.")
    rng = random.Random(seed)
    rapport = (f_max / f_min) ** (1 / (n_poles - 1))
    variance = b_pink ** 2 * math.log(rapport)
    etat = dict(rng=rng, dx=0., dy=0., dz=0., var_pole=variance, b_pink_ref=b_pink,
                taus=[rapport**m / (2 * math.pi * f_max) for m in range(n_poles)])
    for axe in "xyz":
        etat["pink_" + axe] = [math.sqrt(variance) * rng.gauss(0, 1) for _ in range(n_poles)]
    return etat


def echauffement(t, delta_T_inf=2., tau_thermique_s=180.):
    """Écart en kelvins depuis l'allumage des moteurs au début du balayage."""
    if not (math.isfinite(t) and t >= 0 and math.isfinite(tau_thermique_s)
            and tau_thermique_s > 0 and math.isfinite(delta_T_inf)):
        raise ValueError("Vérifier le temps depuis l'allumage et les paramètres thermiques.")
    return -delta_T_inf * math.expm1(-t / tau_thermique_s)


def mesurer_fluxgate(t, dt, Bx, By, Bz, etat, alpha_scale=8.2e-6,
                     beta_offset=(0.3e-9, -0.25e-9, 0.35e-9), alpha_ortho_deg=0.0005,
                     b_white=3e-12, b_pink=3.5e-12, k_rw=0.08e-12,
                     full_scale=100e-6, adc_bits=None, *, delta_T_inf=2., tau_thermique_s=180.):
    """Une lecture. delta_T est l'écart de température (K). L'état évolue à chaque appel."""
    delta_T = echauffement(t, delta_T_inf, tau_thermique_s)
    if dt <= 0 or full_scale <= 0 or (adc_bits is not None and
            (not isinstance(adc_bits, int) or adc_bits < 1)):
        raise ValueError("Vérifier dt, full_scale et la résolution du convertisseur.")
    gauss = etat["rng"].gauss
    angle = math.radians(alpha_ortho_deg * delta_T)
    s, c = math.sin(angle), math.cos(angle)
    entree = (Bx, s * Bx + c * By, s * Bx + s * c * By + c**2 * Bz)
    blanc = [b_white / math.sqrt(2 * dt) * gauss(0, 1) for _ in entree]

    # Les pôles AR(1) ont des échelles de temps distinctes, leur somme approche un bruit rose.
    rose = [0., 0., 0.]
    if b_pink > 0 and etat["b_pink_ref"] > 0:
        for m, tau in enumerate(etat["taus"]):
            a = math.exp(-dt / tau)
            sigma = math.sqrt(etat["var_pole"] * (-math.expm1(-2 * dt / tau)))
            for i, axe in enumerate("xyz"):
                poles = etat["pink_" + axe]
                poles[m] = a * poles[m] + sigma * gauss(0, 1)
                rose[i] += poles[m]
        rose = [p * b_pink / etat["b_pink_ref"] for p in rose]

    mesures = []
    for i, axe in enumerate("xyz"):
        etat["d" + axe] += math.sqrt(3 * dt) * k_rw * gauss(0, 1)
        val = ((1 + alpha_scale * delta_T) * entree[i] + beta_offset[i] * delta_T
               + blanc[i] + rose[i] + etat["d" + axe])
        val = max(-full_scale, min(full_scale, val))
        if adc_bits is not None:
            pas = 2 * full_scale / 2**adc_bits
            val = round(val / pas) * pas
        mesures.append(val)
    return tuple(mesures)
