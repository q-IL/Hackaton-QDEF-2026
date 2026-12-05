# Quantum Defense Hackathon 2026 — Hybrid Quantum Magnetometry for UXO Detection

Airborne **UXO & buried mine detection** simulation and signal-processing pipeline combining a **Cs Atomic OPM** (scalar total-field magnetometer) with a **3-axis Fluxgate** magnetometer mounted on a drone, alongside EM dipole terrain modeling, NQR listening, and AI target detection.

---

## Hybridization Architecture

An **Atomic OPM** offers ~0.01 nT sensitivity and zero long-term drift, but suffers from **heading dead zones and high-gradient saturation** right over metallic targets. A **3-axis Fluxgate** never saturates, but suffers from **axis misalignment, scale/bias errors, and thermal drift**.

Our 5-brick pipeline ([`hybridation/`](hybridation/)) fuses both sensors in real time and post-flight, and compensates for the magnetic signature of the carrier drone:

```mermaid
flowchart LR
    subgraph P1 ["Phase 1 — 3D Flight Calibration (Mine-Free)"]
        C_IN["3D Maneuver\nFluxgate + OPM"] --> B1["B1: 9-Param 3D Calibration\nHuber + Analytic Jacobian + SVD"]
        B1 --> P1_KAL["B2+B3: 6-State EKF + RTS"]
        P1_KAL --> B5C["B5: Tolles-Lawson Fit\n18 Ridge Coefficients"]
    end

    subgraph P2 ["Phase 2 — UXO Survey Pipeline"]
        SENS["Drone Survey\nOPM + 3-Axis Fluxgate"] --> APP1["Apply B1\nB_cal = L (B_fg - b0)"]
        APP1 --> EKF["B2: 6-State EKF (Numba @njit)\nFluxgate First -> Mahalanobis Gate OPM"]
        EKF --> RTS["B3: RTS Smoother (Numba @njit)\nZero Initial Transient"]
        RTS --> TLA["B5: Tolles-Lawson Subtraction\nCarrier Drone Interference Removal"]
        TLA --> OUT["100% Coverage Output\nUXO Maps & Detection"]
    end

    B1 -. "(b0, L)" .-> APP1
    B5C -. "c_TL (18)" .-> TLA
```

---

## Key Benchmark Results

Evaluated on a realistic 6 × 6 m UXO survey with drone interference (`d = 2.2 m`, 1/d³ model), +5.5 K thermal offset + 0.015 K/s drift, and OPM saturation zones ([`hybridation/evaluation.py`](hybridation/evaluation.py)):

| Method | Global RMSE (nT) | Global MAE (nT) | RMSE in OPM Sat. (nT) | Coverage (%) |
| :--- | :---: | :---: | :---: | :---: |
| Fluxgate brut | 604.67 | 554.57 | 635.02 | 100.0 |
| OPM seul | 83.89 | 23.23 | 202.25 | 99.2 |
| Hybride EKF+RTS (sans TL) | 7.02 | 6.48 | 6.67 | 100.0 |
| Fluxgate cal. + TL (B1+B5) | 0.46 | 0.36 | 0.43 | 100.0 |
| Hybride EKF + TL (B1+B2+B5) | 0.56 | 0.24 | 0.28 | 100.0 |
| **Hybride complet + TL (B1-B5)** | **0.37** | **0.16** | **0.28** | **100.0** |

- **Tolles-Lawson Figure of Merit (FOM):** **~95×** drone interference reduction
- **Peak UXO preservation:** **1020.59 nT** reconstructed vs **1020.65 nT** ground truth
- **Throughput (Numba `@njit` + analytic Jacobian):** **~1.37 s** warm simulation for 16,992 samples

<p align="center">
  <img src="hybridation/sorties/05_cartes_comparatives_champ.png" alt="Comparative 2D magnetic maps: ground truth vs OPM vs hybrid pipeline" width="90%" />
</p>
<p align="center">
  <img src="hybridation/sorties/06_courbe_champ_reel_vs_traite.png" alt="Comparative along-track profile: true field vs OPM vs corrected hybrid" width="90%" />
</p>

---

## Repository Layout

| Directory | Description |
| :--- | :--- |
| [`hybridation/`](hybridation/) | 5-brick OPM + Fluxgate hybridization (`calibration_3d.py`, `kalman_hybride.py`, `tolles_lawson.py`, `evaluation.py`, `campagne_capteur_hybride.py`), benchmark outputs, and unit tests. |
| [`modelisation_em/`](modelisation_em/) | Physics engine modeling Earth field, geological noise, buried UXO/mines & debris dipoles, and 3-axis drone trajectory/attitude (`roulis`, `tangage`, `lacet`). |
| [`Capteur quantique/`](Capteur%20quantique/) | Sensor simulators (Cs atomic OPM, NV-center magnetometer, 3-axis Fluxgate with pink noise & thermal drift), campaign generators (`campagne_capteur_2.py`), and Sacha's UXO detection pipeline ([`modele-sacha/`](Capteur%20quantique/modele-sacha/)). |
| [`capteur_atomique/`](capteur_atomique/) | Standalone atomic magnetometer simulation scripts and field maps. |
| [`nqr_ecoute/`](nqr_ecoute/) | Nuclear Quadrupole Resonance (NQR) synthetic signal & receiver listening mockup. |
| [`data/`](data/) | Instructions and download scripts for the **DAF-MIT AIA MagNav** Zenodo open flight dataset ([`data/README.md`](data/README.md)). |
| [`docs/`](docs/) | Team Git workflow and onboarding documentation ([`workflow_détaillé.md`](docs/workflow_détaillé.md), [`aide_nouveaux_utilisateurs.md`](docs/aide_nouveaux_utilisateurs.md)). |

---

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the full hybridization benchmark & regenerate figures

```bash
python hybridation/evaluation.py
```

### 3. Run the test suites

```bash
# Hybridization & sensor integration tests (32 tests)
python -m pytest -v hybridation/test_calibration_3d.py hybridation/test_kalman_hybride.py hybridation/test_tolles_lawson.py hybridation/test_evaluation.py hybridation/test_campagne_hybride.py "Capteur quantique/test_integration_capteurs.py"

# EM terrain modeling tests
PYTHONPATH=modelisation_em python -m pytest -v modelisation_em/tests
```

On Windows PowerShell, set `$env:PYTHONPATH = "modelisation_em"` before running `python -m pytest -v modelisation_em/tests`.

---

## License

See [LICENSE](LICENSE).
