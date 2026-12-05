"""Simulation d'un vol complet du fluxgate dans le repère du drone (teslas)."""
import numpy as np


def _bruit_rose_fft(n, dt, amplitude, f_min, f_max, rng):
    """Trois réalisations indépendantes de densité unilatérale amplitude²/f.

    On extrait le vol d'une série au moins deux fois plus longue pour éviter
    de raccorder artificiellement la dernière lecture à la première. La bande
    trop lente pour cette FFT est approchée par un offset gaussien par axe.
    """
    taille = 1 << (2*n - 1).bit_length()
    df = 1 / (taille * dt)
    freq = np.fft.rfftfreq(taille, dt)
    spectre = np.zeros((len(freq), 3), dtype=complex)
    # Chaque bin représente une bande de largeur df. Intégrer 1/f sur
    # l'intersection avec [f_min, f_max] conserve la puissance aux deux bords.
    bas = np.maximum(freq[1:] - df/2, f_min)
    haut = np.minimum(freq[1:] + df/2, f_max)
    indices = np.flatnonzero(haut > bas)
    puissances = amplitude**2 * np.log(haut[indices] / bas[indices])
    tirages = rng.normal(size=(2, len(indices), 3))
    # irfft divise par taille et combine les deux fréquences conjuguées.
    coeff = taille * np.sqrt(puissances[:, None]) / 2
    spectre[indices + 1] = coeff * (tirages[0] + 1j * tirages[1])
    if len(indices) and indices[-1] + 1 == taille // 2:
        # Le bin de Nyquist est réel, sans partenaire conjugué.
        spectre[-1] = taille * np.sqrt(puissances[-1]) * tirages[0, -1]
    limite_lente = min(df/2, f_max)
    if limite_lente > f_min:
        sigma = amplitude * np.sqrt(np.log(limite_lente / f_min))
        spectre[0] = taille * rng.normal(scale=sigma, size=3)
    return np.fft.irfft(spectre, n=taille, axis=0)[:n]


def mesurer_fluxgate(temps_s, dt, champ_T, *, graine=2026, b_pink=3.5e-12,
                     f_min=1e-4, f_max=20., b_white=3e-12, k_rw=0.08e-12,
                     delta_T_inf=2., tau_thermique_s=180., alpha_scale=8.2e-6,
                     beta_offset=(0.3e-9, -0.25e-9, 0.35e-9), alpha_ortho_deg=0.0005,
                     full_scale=100e-6, adc_bits=None):
    """Renvoie (mesures en T de forme N×3, échauffement en K de longueur N).

    temps_s contient les dates depuis l'allumage, régulièrement espacées de dt.
    champ_T contient le vecteur (avant, gauche, haut) à ces mêmes dates.
    """
    t = np.asarray(temps_s, dtype=float)
    b = np.asarray(champ_T, dtype=float)
    offset = np.asarray(beta_offset, dtype=float)
    if (t.ndim != 1 or not t.size or b.shape != (len(t), 3)
            or not np.isfinite(t).all() or not np.isfinite(b).all() or t[0] < 0
            or not np.isfinite(dt) or dt <= 0 or not np.allclose(np.diff(t), dt, atol=1e-12, rtol=1e-8)):
        raise ValueError("Il faut un vecteur fini par date sur une grille régulière de pas dt > 0.")
    if (offset.shape != (3,) or not np.isfinite(offset).all()
            or not np.isfinite([tau_thermique_s, delta_T_inf, alpha_scale, alpha_ortho_deg,
                                full_scale, b_white, b_pink, k_rw, f_min, f_max]).all()
            or min(full_scale, tau_thermique_s) <= 0 or min(b_white, b_pink, k_rw) < 0
            or not 0 < f_min < f_max or (b_pink and f_max >= 0.5/dt)):
        raise ValueError("Vérifier les réglages thermiques, la pleine échelle et les bandes de bruit.")
    if adc_bits is not None and (not isinstance(adc_bits, (int, np.integer)) or adc_bits < 1):
        raise ValueError("adc_bits doit être un entier positif ou None.")

    temperature = -delta_T_inf * np.expm1(-t / tau_thermique_s)
    angle = np.deg2rad(alpha_ortho_deg * temperature)
    s, c = np.sin(angle), np.cos(angle)
    x, y, z = b.T
    mesure = np.column_stack((x, s*x + c*y, s*x + s*c*y + c*c*z))
    mesure *= (1 + alpha_scale * temperature[:, None])
    mesure += temperature[:, None] * offset

    # Les graines distinctes permettent de désactiver une source sans changer les autres.
    blanc, rose, marche = [np.random.default_rng(source)
                           for source in np.random.SeedSequence(graine).spawn(3)]
    if b_white:
        mesure += blanc.normal(scale=b_white / np.sqrt(2*dt), size=b.shape)
    if b_pink:
        mesure += _bruit_rose_fft(len(t), dt, b_pink, f_min, f_max, rose)
    if k_rw:
        increments = marche.normal(scale=k_rw * np.sqrt(3*dt), size=b.shape)
        mesure += np.cumsum(increments, axis=0)

    np.clip(mesure, -full_scale, full_scale, out=mesure)
    if adc_bits is not None:
        pas = 2 * full_scale / (2 ** int(adc_bits))
        mesure = np.rint(mesure / pas) * pas
    return mesure, temperature
