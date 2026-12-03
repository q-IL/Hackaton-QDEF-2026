from dataclasses import dataclass
import numpy as np

from hybridation.calibration_3d import ResultatCalibration3D, appliquer_calibration

_I3 = np.eye(3, dtype=float)
_I6 = np.eye(6, dtype=float)
_H_FG = np.hstack([_I3, _I3])
_F_SAUT = np.zeros((6, 6), dtype=float)
_F_SAUT[3:6, 3:6] = _I3


# ---------------------------------------------------------------------------
# Bloc A — Configuration et résultat
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParametresKalman:
    """Paramètres physiques du filtre EKF hybride à 6 états (OPM scalaire + Fluxgate 3 axes)."""

    sigma_fg_nT: float = 0.1            # Bruit de mesure par axe du Fluxgate [nT]
    sigma_opm_nT: float = 0.01          # Bruit de mesure de l'OPM scalaire [nT]
    sigma_B_rw: float = 2e4             # Bruit de modèle sur B [nT/sqrt(s)] (suit les virages et pics)
    sigma_derive_b: float = 0.2         # Vitesse de dérive du biais résiduel [nT/sqrt(s)]
    sigma_B0_nT: float = 1e3            # Incertitude initiale sur B [nT]
    sigma_b0_nT: float | None = None    # Incertitude initiale sur db [nT] (None -> 1.0 avec cal, 20.0 sinon)
    seuil_mahalanobis_sq: float = 16.0  # Seuil chi² (4 sigma) de rejet OPM (gating) [-]
    seuil_saut_dt_s: float = 0.5        # Seuil de détection d'un saut inter-lignes [s]

    def __post_init__(self) -> None:
        champs = (
            "sigma_fg_nT",
            "sigma_opm_nT",
            "sigma_B_rw",
            "sigma_derive_b",
            "sigma_B0_nT",
            "seuil_mahalanobis_sq",
            "seuil_saut_dt_s",
        )
        for nom in champs:
            val = float(getattr(self, nom))
            if not np.isfinite(val) or val <= 0.0:
                raise ValueError(f"{nom} doit être fini et strictement positif (reçu {val}).")
        if self.sigma_b0_nT is not None:
            val = float(self.sigma_b0_nT)
            if not np.isfinite(val) or val <= 0.0:
                raise ValueError(f"sigma_b0_nT doit être fini et strictement positif (reçu {val}).")


@dataclass(frozen=True)
class ResultatKalman:
    """Sortie complète du filtre EKF hybride (et historique pour lisseur RTS)."""

    t_s: np.ndarray              # (N,) temps [s]
    B_est_nT: np.ndarray         # (N, 3) champ vectoriel estimé dans le repère corps [nT]
    module_est_nT: np.ndarray    # (N,) norme ||B_est|| fusionnée [nT]
    biais_est_nT: np.ndarray     # (N, 3) biais résiduel estimé du Fluxgate [nT]
    opm_utilise: np.ndarray      # (N,) booléen, True si la mesure OPM a été intégrée
    d2_mahalanobis: np.ndarray   # (N,) score chi² OPM (NaN si absent ou saturé)
    saut_ligne: np.ndarray       # (N,) booléen, True lors d'un saut inter-lignes

    # Historiques complets pour le lisseur RTS (Brique 3)
    x_filt: np.ndarray           # (N, 6)
    P_filt: np.ndarray           # (N, 6, 6)
    x_pred: np.ndarray           # (N, 6)
    P_pred: np.ndarray           # (N, 6, 6)
    F_hist: np.ndarray           # (N, 6, 6)


@dataclass(frozen=True)
class ResultatRTS:
    """Sortie complète du lisseur Rauch-Tung-Striebel (Brique 3)."""

    t_s: np.ndarray              # (N,) temps [s]
    B_est_nT: np.ndarray         # (N, 3) champ vectoriel lissé dans le repère corps [nT]
    module_est_nT: np.ndarray    # (N,) norme ||B_est|| lissée [nT]
    biais_est_nT: np.ndarray     # (N, 3) biais résiduel lissé du Fluxgate [nT]
    opm_utilise: np.ndarray      # (N,) booléen hérité du passage aller
    d2_mahalanobis: np.ndarray   # (N,) score chi² OPM hérité du passage aller
    saut_ligne: np.ndarray       # (N,) booléen hérité du passage aller
    x_lisse: np.ndarray          # (N, 6)
    P_lisse: np.ndarray          # (N, 6, 6)


# ---------------------------------------------------------------------------
# Bloc B — Cœur mathématique EKF (fonctions pures à 6 états)
# ---------------------------------------------------------------------------


def construire_F_Q(
    dt: float,
    params: ParametresKalman,
) -> tuple[np.ndarray, np.ndarray]:
    """Construit la matrice de transition F et de bruit de modèle Q sur un pas dt."""
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"dt doit être fini et strictement positif, reçu {dt}.")

    F = _I6.copy()
    Q = np.zeros((6, 6), dtype=float)
    Q[0:3, 0:3] = (params.sigma_B_rw ** 2) * dt * _I3
    Q[3:6, 3:6] = (params.sigma_derive_b ** 2) * dt * _I3
    return F, Q


def predire(
    x: np.ndarray,
    P: np.ndarray,
    dt: float,
    params: ParametresKalman,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Étape de prédiction du filtre de Kalman."""
    F, Q = construire_F_Q(dt, params)
    x_p = F @ x
    P_p = F @ P @ F.T + Q
    P_p = 0.5 * (P_p + P_p.T)
    return x_p, P_p, F


def maj_fluxgate(
    x: np.ndarray,
    P: np.ndarray,
    z_fg_cal: np.ndarray,
    sigma_fg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Mise à jour linéaire par la mesure Fluxgate 3 axes (z = B + db + v)."""
    if not np.all(np.isfinite(z_fg_cal)):
        return x, P

    R = (sigma_fg ** 2) * _I3
    y = z_fg_cal - (x[0:3] + x[3:6])
    HP = P[0:3, :] + P[3:6, :]
    S = HP[:, 0:3] + HP[:, 3:6] + R
    K = np.linalg.solve(S, HP).T

    x_new = x + K @ y
    IKH = _I6 - K @ _H_FG
    P_new = IKH @ P @ IKH.T + K @ R @ K.T
    P_new = 0.5 * (P_new + P_new.T)
    return x_new, P_new


def maj_opm(
    x: np.ndarray,
    P: np.ndarray,
    z_opm: float,
    sature: bool,
    sigma_opm: float,
    seuil_d2: float,
) -> tuple[np.ndarray, np.ndarray, bool, float]:
    """Mise à jour non linéaire par l'OPM scalaire (z = ||B|| + v) avec gating chi²."""
    if sature or not np.isfinite(z_opm) or z_opm <= 0.0:
        return x, P, False, float(np.nan)

    B = x[0:3]
    r = float(np.linalg.norm(B))
    if r < 1e-9:
        return x, P, False, float(np.nan)

    u = B / r
    PHt = P[:, 0:3] @ u
    S = float(u @ PHt[0:3] + sigma_opm ** 2)
    y = float(z_opm - r)
    d2 = float((y * y) / S)
    if d2 > seuil_d2:
        return x, P, False, d2

    K = PHt / S
    x_new = x + K * y
    H_row = np.zeros(6, dtype=float)
    H_row[0:3] = u
    IKH = _I6 - np.outer(K, H_row)
    P_new = IKH @ P @ IKH.T + (sigma_opm ** 2) * np.outer(K, K)
    P_new = 0.5 * (P_new + P_new.T)
    return x_new, P_new, True, d2


# ---------------------------------------------------------------------------
# Bloc C — Boucle principale du filtre hybride
# ---------------------------------------------------------------------------


def filtrer_kalman_hybride(
    t_s: np.ndarray,
    B_fg: np.ndarray,
    B_opm: np.ndarray,
    *,
    cal: ResultatCalibration3D | None = None,
    atomique_sature: np.ndarray | None = None,
    params: ParametresKalman | None = None,
) -> ResultatKalman:
    """Fusionne les mesures Fluxgate 3 axes et OPM scalaire par EKF à 6 états."""
    if params is None:
        params = ParametresKalman()

    t_arr = np.asarray(t_s, dtype=float)
    B_fg_arr = np.asarray(B_fg, dtype=float)
    B_opm_arr = np.asarray(B_opm, dtype=float)

    if t_arr.ndim != 1 or t_arr.shape[0] < 1:
        raise ValueError(f"t_s doit être 1D non vide, reçu {t_arr.shape}.")
    n = int(t_arr.shape[0])
    if not np.all(np.isfinite(t_arr)) or (n > 1 and np.any(np.diff(t_arr) <= 0.0)):
        raise ValueError("t_s doit être fini et strictement croissant.")
    if B_fg_arr.shape != (n, 3):
        raise ValueError(f"B_fg doit être de shape ({n}, 3), reçu {B_fg_arr.shape}.")
    if B_opm_arr.shape != (n,):
        raise ValueError(f"B_opm doit être de shape ({n},), reçu {B_opm_arr.shape}.")

    if atomique_sature is not None:
        sat_arr = np.asarray(atomique_sature, dtype=bool)
        if sat_arr.shape != (n,):
            raise ValueError(f"atomique_sature doit être de shape ({n},), reçu {sat_arr.shape}.")
    else:
        sat_arr = None

    B_fg_cal = appliquer_calibration(B_fg_arr, cal.L, cal.b0) if cal is not None else B_fg_arr.copy()

    valides_fg = np.flatnonzero(np.all(np.isfinite(B_fg_cal), axis=1))
    if valides_fg.size == 0:
        raise ValueError("B_fg ne contient aucune mesure finie pour initialiser le filtre.")
    B_fg_init = B_fg_cal[valides_fg[0]]

    sigma_b0 = (
        float(params.sigma_b0_nT)
        if params.sigma_b0_nT is not None
        else (1.0 if cal is not None else 20.0)
    )

    x = np.zeros(6, dtype=float)
    x[0:3] = B_fg_init

    P = np.zeros((6, 6), dtype=float)
    P[0:3, 0:3] = (params.sigma_B0_nT ** 2) * _I3
    P[3:6, 3:6] = (sigma_b0 ** 2) * _I3

    x_filt = np.empty((n, 6), dtype=float)
    P_filt = np.empty((n, 6, 6), dtype=float)
    x_pred = np.empty((n, 6), dtype=float)
    P_pred = np.empty((n, 6, 6), dtype=float)
    F_hist = np.empty((n, 6, 6), dtype=float)
    opm_utilise = np.zeros(n, dtype=bool)
    d2_mahalanobis = np.full(n, np.nan, dtype=float)
    saut_ligne = np.zeros(n, dtype=bool)

    for k in range(n):
        if k == 0:
            F_k = _I6.copy()
            x_p = x.copy()
            P_p = P.copy()
        else:
            dt = float(t_arr[k] - t_arr[k - 1])
            if dt > params.seuil_saut_dt_s:
                saut_ligne[k] = True
                F_k = _I6.copy()
                b_prev = x[3:6].copy()
                P_bb = P[3:6, 3:6] + (params.sigma_derive_b ** 2) * dt * _I3

                x_p = np.zeros(6, dtype=float)
                if np.all(np.isfinite(B_fg_cal[k])):
                    x_p[0:3] = B_fg_cal[k] - b_prev
                else:
                    x_p[0:3] = x[0:3]
                x_p[3:6] = b_prev

                P_p = np.zeros((6, 6), dtype=float)
                P_p[0:3, 0:3] = (params.sigma_B0_nT ** 2) * _I3
                P_p[3:6, 3:6] = P_bb
            else:
                x_p, P_p, F_k = predire(x, P, dt, params)

        x_pred[k] = x_p
        P_pred[k] = P_p
        F_hist[k] = F_k

        x, P = maj_fluxgate(x_p, P_p, B_fg_cal[k], params.sigma_fg_nT)
        sature_k = False if sat_arr is None else bool(sat_arr[k])
        x, P, utilise_k, d2_k = maj_opm(
            x,
            P,
            float(B_opm_arr[k]),
            sature_k,
            params.sigma_opm_nT,
            params.seuil_mahalanobis_sq,
        )

        x_filt[k] = x
        P_filt[k] = P
        opm_utilise[k] = utilise_k
        d2_mahalanobis[k] = d2_k

    B_est = x_filt[:, 0:3].copy()
    module_est = np.linalg.norm(B_est, axis=1)
    biais_est = x_filt[:, 3:6].copy()

    return ResultatKalman(
        t_s=t_arr.copy(),
        B_est_nT=B_est,
        module_est_nT=module_est,
        biais_est_nT=biais_est,
        opm_utilise=opm_utilise,
        d2_mahalanobis=d2_mahalanobis,
        saut_ligne=saut_ligne,
        x_filt=x_filt,
        P_filt=P_filt,
        x_pred=x_pred,
        P_pred=P_pred,
        F_hist=F_hist,
    )


def lisseur_rts(res: ResultatKalman) -> ResultatRTS:
    """Passe rétrograde de Rauch-Tung-Striebel (post-traitement sans retard causal)."""
    n = int(res.t_s.shape[0])
    x_s = res.x_filt.copy()
    P_s = res.P_filt.copy()

    for k in range(n - 2, -1, -1):
        F_eff = _F_SAUT if res.saut_ligne[k + 1] else res.F_hist[k + 1]
        G = np.linalg.solve(res.P_pred[k + 1], F_eff @ res.P_filt[k]).T
        x_s[k] = res.x_filt[k] + G @ (x_s[k + 1] - res.x_pred[k + 1])
        P_k = res.P_filt[k] + G @ (P_s[k + 1] - res.P_pred[k + 1]) @ G.T
        P_s[k] = 0.5 * (P_k + P_k.T)

    B_est = x_s[:, 0:3].copy()
    module_est = np.linalg.norm(B_est, axis=1)
    biais_est = x_s[:, 3:6].copy()

    return ResultatRTS(
        t_s=res.t_s.copy(),
        B_est_nT=B_est,
        module_est_nT=module_est,
        biais_est_nT=biais_est,
        opm_utilise=res.opm_utilise.copy(),
        d2_mahalanobis=res.d2_mahalanobis.copy(),
        saut_ligne=res.saut_ligne.copy(),
        x_lisse=x_s,
        P_lisse=P_s,
    )
