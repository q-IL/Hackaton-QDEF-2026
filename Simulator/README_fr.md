# Banc de Test Virtuel de Capteurs Magnétiques (`Simulator/`)

*[Read in English](README.md)*

**Hackathon Quantique Défense (Adopt AI, Grand Palais, 2–4 décembre 2026)**

Un banc de test physique modulaire en Python permettant de simuler un terrain magnétique de **100 × 100 m** (champ terrestre + fond géologique + dérive diurne + mines enfouies et débris métalliques), une **plateforme drone** (rotations, bras de levier, interférences moteurs/ESC) et des **capteurs enfichables** (les modèles de capteurs développés par l'équipe, évalués face aux capteurs de référence OPM atomique et Fluxgate 3 axes).

---

## Sommaire

1. [Vue d'ensemble : comment fonctionne le simulateur](#1-vue-densemble--comment-fonctionne-le-simulateur)
2. [Comprendre un projet Python multi-fichiers](#2-comprendre-un-projet-python-multi-fichiers)
3. [Carte fichier par fichier](#3-carte-fichier-par-fichier)
4. [Installation initiale et lancement des tests](#4-installation-initiale-et-lancement-des-tests)
5. [Conventions physiques et d'ingénierie (contrat d'équipe)](#5-conventions-physiques-et-dingénierie-contrat-déquipe)
6. [Lancer les visualisations et démonstrations](#6-lancer-les-visualisations-et-démonstrations)
7. [Guide équipe : brancher votre propre capteur](#7-guide-équipe--brancher-votre-propre-capteur)
8. [Guide pour la calibration, la compensation et la détection](#8-guide-pour-la-calibration-la-compensation-et-la-détection)
9. [Utiliser les jeux de données réels (Pawnee Site 2 & USGS)](#9-utiliser-les-jeux-de-données-réels-pawnee-site-2--usgs)
10. [Dépannage et bonnes pratiques Git](#10-dépannage-et-bonnes-pratiques-git)

---

## 1. Vue d'ensemble : comment fonctionne le simulateur

Le simulateur fonctionne comme une **chaîne d'assemblage physique en 4 étapes**. Chaque étape est isolée dans ses propres fichiers Python afin que plusieurs membres de l'équipe puissent travailler en parallèle sans casser le code des autres :

```text
ÉTAPE 1 : Monde Physique (ENU)        ÉTAPE 2 : Plateforme Drone       ÉTAPE 3 : Magnétomètres           ÉTAPE 4 : Évaluation & Graphes
──────────────────────────────        ──────────────────────────       ───────────────────────           ──────────────────────────────
MagneticEnvironment                   DroneSimulator                   Capteurs de l'équipe              SensorTestBench / src/viz/
  + UniformEarthField (B0)       ──►    + FlightTrajectory        ──►    (CallableSensor ou         ──►    + Erreur vs vérité terrain
  + BackgroundFieldSource               + Bras de levier (boom)           sous-classe MagneticSensor)      + Tableau comparatif benchmark
  + DiurnalDriftSource                  + Rotation ENU → corps         Capteurs de référence (benchmark)   + Cartes 2D champ & mines
  + DipoleCollection                    + Perturbations : permanent,     + OPMSensor (QTFM Gen-2)          + Séries temporelles de vol
    (Mines + Clutter)                     induit, courants de Foucault,  + FluxgateSensor (FGM3D)          + Export .npz / .csv
                                          courant moteurs/ESC I(t)
```

**Pourquoi cette architecture est efficace :**
- L'**Étape 1** ne sait *rien* des drones, des capteurs ou des graphiques. Si on lui demande *« Quel est le vecteur magnétique 3D exact $\mathbf{B} = [B_E, B_N, B_U]$ en nT aux coordonnées $(x, y, z)$ à l'instant $t$ ? »*, elle renvoie la vérité terrain physique exacte.
- L'**Étape 2** fait voler un drone virtuel dans l'Étape 1, décale la position du capteur selon le bras de levier, fait tourner $\mathbf{B}$ dans le repère incliné du drone et injecte les interférences magnétiques du porteur.
- L'**Étape 3** transmet le vecteur magnétique $\mathbf{B}$ en chaque point à **n'importe quel programme de capteur** (les modèles quantiques/classiques de vos coéquipiers, ou nos capteurs benchmark OPM et Fluxgate) pour produire les mesures simulées.
- L'**Étape 4** compare chaque capteur à la vérité terrain exacte et aux capteurs de référence.

---

## 2. Comprendre un projet Python multi-fichiers

Si c'est votre premier projet Python multi-fichiers, voici les 5 notions essentielles pour tout comprendre dans `Simulator/` :

### 1. Les dossiers contenant `__init__.py` sont des *packages* Python
Dès que Python voit un fichier `__init__.py` dans un dossier (par exemple `src/env/__init__.py`), il considère ce dossier comme un package importable. C'est ce qui permet d'écrire depuis n'importe quel fichier :
```python
from src.env import MagneticEnvironment, UniformEarthField, SensorTestBench
from src.data_pipeline.loader import load_field, load_ground_truth
```
Inutile de retenir quel fichier interne définit quelle classe : `src/env/__init__.py` ré-exporte toutes les classes publiques au même endroit.

### 2. Pourquoi découper le code en `src/env/`, `src/data_pipeline/`, `src/viz/`, `tests/`, `data/`
- **`src/env/`** = **Physique pure et moteur de simulation** (NumPy + SciPy uniquement, **aucun** import `matplotlib`). Séparer le calcul de l'affichage rend la simulation rapide, testable et utilisable sur serveur sans écran.
- **`src/data_pipeline/`** = **Chargement et préparation des données** (cartes `.npz`, tables de mines `.csv`, jeux de données réels Pawnee et USGS). Toute l'équipe passe par `loader.py` pour garder un format unique.
- **`src/viz/`** = **Scripts d'affichage** (`matplotlib` est utilisé *uniquement* ici).
- **`examples/`** = **Scripts d'exemple prêts à exécuter** pour aider l'équipe à brancher son code.
- **`tests/`** = **Vérifications automatisées** (physique et intégrité logicielle). Une seule commande exécute 29 tests en moins d'une seconde.
- **`data/raw/` vs `data/processed/`** :
  - `data/raw/` est **ignoré par Git** (les gros CSV/PDF bruts restent sur votre machine et ne saturent pas GitHub).
  - `data/processed/` est **versionné dans Git** (artefacts compacts `.npz`, `.csv`, `.json` pesant ~3,5 Mo au total, immédiatement prêts après un `git pull`).

### 3. Lancer un module (`python -m ...`) vs exécuter un fichier directement
Dans un projet multi-fichiers, les imports comme `from src.env import ...` supposent que Python connaît le dossier racine `Simulator/`.
- **Bonne pratique en terminal (depuis `Simulator/`) :**
  ```powershell
  cd Simulator
  python -m src.viz.plot_scenario --scenario easy --show
  ```
  L'option `-m` indique à Python : *« Pars du dossier courant (`Simulator/`) et exécute ce module dans le package. »*
- **Bouton ▶ Run dans VS Code :** nous avons ajouté un petit bloc `sys.path` en tête de chaque script exécutable (`viz/`, `examples/`, `tests/`, `extract_*.py`), donc le bouton ▶ de VS Code fonctionne directement sans configuration supplémentaire.

### 4. Rôle de `pyproject.toml` et `requirements.txt`
- `requirements.txt` liste les bibliothèques Python nécessaires (`numpy`, `scipy`, et en option `matplotlib`, `ppigrf`, `pytest`).
- `pyproject.toml` est le fichier de configuration standard des projets Python modernes (métadonnées du package, dépendances optionnelles et configuration `pytest`).

### 5. Aléatoire reproductible (`np.random.default_rng(seed)`)
Plutôt que d'utiliser un état global `np.random.seed(...)`, chaque composant stochastique accepte un générateur explicite `rng=np.random.default_rng(seed)` (ou `seed=...`). À graine identique, on obtient exactement le même champ de mines, la même géologie et le même bruit capteur — indispensable pour comparer équitablement deux capteurs.

---

## 3. Carte fichier par fichier

```text
Simulator/
├── README.md                              # Documentation complète en anglais
├── README_fr.md                           # ← Vous êtes ici (version française)
├── .gitignore                             # Exclut data/raw/, caches & .venv de Git
├── pyproject.toml                         # Métadonnées du projet & config pytest
├── requirements.txt                       # Dépendances Python
│
├── data/
│   ├── raw/                               # Ignoré par Git : déposer ici les CSV bruts USGS/Pawnee
│   └── processed/                         # Versionné (< 5 Mo au total) : fichiers prêts à l'emploi
│       ├── field_v0_mock.npz              # Carte de base 100x100 m Terre + géologie (Paris-Saclay)
│       ├── gt_easy.csv                    # 15 mines + 500 débris métalliques peu profonds
│       ├── gt_medium.csv                  # 25 mines + 1 500 débris métalliques
│       ├── gt_hard.csv                    # 35 mines + 3 000 débris métalliques
│       ├── mine_catalog.json              # Catalogue dipolaire + statistiques réelles Pawnee Site 2
│       ├── pawnee_magnimbus_1m.npz        # Vol réel Pawnee Site 2 QuSpin OPM (50 Hz ENU)
│       └── pawnee_magdrone_1m.npz         # Vol réel Pawnee Site 2 SENSYS Fluxgate (50 Hz ENU)
│
├── src/
│   ├── env/                               # PHYSIQUE PURE (zéro import matplotlib)
│   │   ├── __init__.py                    # Exports de l'API publique
│   │   ├── constants.py                   # Axes ENU, constantes physiques, presets (F, I, D)
│   │   ├── world.py                       # Classe abstraite FieldSource, MagneticEnvironment, PlaneSample
│   │   ├── earth.py                       # UniformEarthField, BackgroundFieldSource, DiurnalDriftSource
│   │   ├── dipoles.py                     # DipoleCollection, TARGET_CATALOG, generate_scenario()
│   │   ├── platform.py                    # DroneSimulator, DroneMagneticModel, générateurs de trajectoires
│   │   ├── sensor_interface.py            # MagneticSensor ABC, CallableSensor, SensorTestBench
│   │   └── sensors.py                     # Capteurs de référence (OPMSensor, FluxgateSensor, HybridSensorSuite)
│   │
│   ├── data_pipeline/                     # CHARGEMENT & EXTRACTION DE DONNÉES
│   │   ├── loader.py                      # Point d'entrée unique : load_field, load_ground_truth, load_catalog, load_flight
│   │   ├── extract_igrf.py                # Génère field_v0_mock.npz
│   │   ├── generate_scenarios.py          # Génère gt_easy.csv, gt_medium.csv, gt_hard.csv
│   │   ├── extract_pawnee.py              # Parse les CSV réels Pawnee Site 2 -> mine_catalog.json & vols .npz
│   │   └── extract_usgs.py                # Traite le levé drone USGS -> field_v1_usgs.npz
│   │
│   └── viz/                               # SCRIPTS DE VISUALISATION (matplotlib uniquement ici)
│       ├── plot_earth_field.py            # Phase 1 : cartes 2D champ terrestre + fond géologique
│       ├── plot_scenario.py               # Phase 2 : cartes 2D mines + clutter
│       └── plot_flight.py                 # Phase 3 : ellipse en vol stationnaire 360° & télémétrie de vol
│
├── examples/
│   └── plug_custom_sensor.py              # Script de démarrage pour brancher les capteurs de l'équipe
│
└── tests/                                 # VÉRIFICATION AUTOMATISÉE (29 tests)
    ├── test_phase1_earth.py               # Champ terrestre, signes ENU, zéro matplotlib, vitesse < 20 ms
    ├── test_phase2_dipoles.py             # Loi dipolaire exacte (+200/+25 nT), scénarios, USGS & Pawnee
    ├── test_phase3_platform_sensors.py    # Rotation 360° ellipse, sauts ESC, bruit OPM/Fluxgate & identité hybride
    └── test_sensor_interface.py           # Interface enfichable & tableau comparatif benchmark
```

---

## 4. Installation initiale et lancement des tests

### 1. Utiliser Python 3.12 (recommandé)
Vérifiez que votre terminal / VS Code utilise **Python 3.10 à 3.12** (évitez les pré-versions Python 3.15, souvent sans paquets précompilés pour `scipy` ou `matplotlib`).

Vérifier votre version :
```powershell
python --version
```

### 2. Installer les dépendances
Depuis le dossier `Simulator/` :
```powershell
cd Simulator
pip install numpy scipy matplotlib
```
Dépendances optionnelles :
- `pip install ppigrf` — active le modèle géomagnétique exact IGRF-14 (s'il n'est pas installé, le simulateur bascule automatiquement sur le modèle analytique `(F, I, D)` intégré, sans erreur).
- `pip install pytest` — lanceur de tests alternatif (tous les tests tournent aussi avec `unittest` inclus dans Python).

### 3. Vérifier que tout fonctionne
```powershell
cd Simulator
python -m unittest discover -s tests -v
```
Vous devez obtenir **`Ran 29 tests ... OK`** en moins d'une seconde.

---

## 5. Conventions physiques et d'ingénierie (contrat d'équipe)

Tous les modules de `Simulator/` respectent strictement ces règles afin que le code de chaque coéquipier s'intègre sans friction :

| Notion | Convention | Détails |
| --- | --- | --- |
| **Repère de coordonnées** | **ENU** (East, North, Up) | `+x` = Est `[0, 100] m`, `+y` = Nord `[0, 100] m`, `+z` = Haut (`z = 0` = sol plat). Les mines enfouies sont à `z <= 0` ; le drone vole à `z > 0`. |
| **Unités** | SI + nanoteslas | Positions en **`m`**, temps en **`s`**, champs magnétiques en **`nT`**, moments dipolaires en **`A·m²`**, angles en **radians** en interne. |
| **Règle vectorielle** | Toujours sommer en 3D | Chaque `FieldSource.field_at(pos_enu, t)` reçoit une matrice `(N, 3)` et renvoie `(N, 3)` (`[B_E, B_N, B_U]` en `nT`). On ne somme jamais des anomalies scalaires ; la norme `\|\|B\|\|` est calculée uniquement au niveau du capteur scalaire. |
| **Presets terrestres** | Paris-Saclay / Pawnee | `paris_saclay` : `\|\|B0\|\| ≈ 48 100 nT`, inclinaison `64,2°` vers le bas (`B_N > 0, B_U < 0`), déclinaison `1,8° E`. `pawnee_ok` : `\|\|B0\|\| ≈ 50 200 nT`, inclinaison `64,5°`. |
| **Physique dipolaire** | Dipôle ponctuel exact | $\mathbf{B}(\mathbf{r}) = 100\left(\frac{3(\mathbf{m}\cdot\mathbf{r})\mathbf{r}}{r^5} - \frac{\mathbf{m}}{r^3}\right)$ en `nT` avec $r \ge 10^{-3}\text{ m}$. Chaque mine combine moment induit ($\parallel \hat{\mathbf{b}}_0$) et rémanent. |
| **Repère corps drone** | Angles d'Euler ZYX `(roll, pitch, yaw)` | `R_ENU_to_body = (R_z(yaw) @ R_y(pitch) @ R_x(roll))^T`. Quand `roll = pitch = yaw = 0`, le repère corps coïncide avec ENU. |

---

## 6. Lancer les visualisations et démonstrations

Toutes les commandes ci-dessous fonctionnent depuis la racine du dépôt **ou** depuis `Simulator/`. Ajoutez `--show` pour afficher une fenêtre interactive, ou `--save mon_graphe.png` pour enregistrer directement l'image.

### Phase 1 : Champ terrestre + fond géologique
```powershell
# Carte d'anomalies 2x2 (||B||, B_E, B_N, B_U) à z = 1,0 m AGL
python Simulator/src/viz/plot_earth_field.py --field v0 --z 1.0 --show

# Même carte avec dérive diurne et valeurs absolues (--raw)
python Simulator/src/viz/plot_earth_field.py --field v0 --z 1.0 --diurnal --raw --show
```

### Phase 2 : Scénarios de champs de mines + clutter
```powershell
# Scénario facile (15 mines métalliques AT/AP + 500 débris) à 1,0 m AGL
python Simulator/src/viz/plot_scenario.py --scenario easy --z 1.0 --show

# Scénario moyen à 0,5 m AGL avec superposition des points de clutter
python Simulator/src/viz/plot_scenario.py --scenario medium --z 0.5 --show-clutter --show

# Vue mines seules (sans clutter ni fond géologique)
python Simulator/src/viz/plot_scenario.py --scenario hard --z 0.5 --mines-only --no-bg --show
```

### Phase 3 : Vol drone, ellipse décalée et télémétrie capteurs
```powershell
# Vérification vol stationnaire 360° : ||B_ENU|| constant vs ellipse Fluxgate + saut ESC
python Simulator/src/viz/plot_flight.py --mode hover --show

# Balayage en créneau (20x20 m) au-dessus d'un champ de mines (Vrai ||B|| vs OPM vs Fluxgate)
python Simulator/src/viz/plot_flight.py --mode survey --scenario easy --show
```

### Démonstration de branchement de capteurs personnalisés
```powershell
python Simulator/examples/plug_custom_sensor.py
```

---

## 7. Guide équipe : brancher votre propre capteur

Si vous développez un modèle de **capteur quantique (OPM)**, de **fluxgate** ou de **capteur hybride**, vous n'avez **pas** besoin de modifier les fichiers physiques de `src/env/`.

Votre programme n'a besoin que d'une seule interface :
> **Entrée :** un vecteur de champ magnétique 3D `b_nt = [Bx, By, Bz]` (en `nT`) en un point donné
> **Sortie :** la lecture de votre capteur (`float` en `nT` pour un capteur scalaire, ou `[Bx_mes, By_mes, Bz_mes]` en `nT` pour un capteur vectoriel 3 axes)

### Option A — Brancher une simple fonction Python (le plus rapide)

```python
import numpy as np
from src.data_pipeline.loader import load_field, load_ground_truth
from src.env import (
    CallableSensor,
    SensorTestBench,
    format_comparison_table,
    generate_lawnmower_trajectory,
)

# 1. Écrivez votre fonction capteur : B [nT] -> mesure [nT]
def mon_capteur_quantique(b_nt: np.ndarray, rng=None) -> float:
    gen = rng if rng is not None else np.random.default_rng()
    b_mag = float(np.linalg.norm(b_nt))
    # Remplacez cette ligne par votre modèle physique (bruit, zone morte, bande passante, etc.)
    return b_mag + float(gen.normal(0.0, 0.05))

# 2. Construisez le monde virtuel (Terre + géologie + mines)
env = load_field("v0").to_environment(dipoles=load_ground_truth("easy"))
bench = SensorTestBench(env=env)

# 3. Test ponctuel en un point 3D (x, y, z) [m]
single = bench.run_point(mon_capteur_quantique, pos_enu=(50.0, 50.0, 1.0), t=0.0)
print("Vrai B_ENU :", single["b_true_enu_nt"], "-> Lecture :", single["reading_nt"])

# 4. Encapsulez et comparez sur un vol complet face aux capteurs de référence OPM & Fluxgate
sensor = CallableSensor(mon_capteur_quantique, name="mon_opm", output_type="scalar")
traj = generate_lawnmower_trajectory(
    x_bounds=(40.0, 50.0),
    y_bounds=(40.0, 50.0),
    line_spacing_m=2.0,
    altitude_m=1.8,       # avec bras de levier -0,8 m -> ~1,0 m AGL au capteur
    speed_mps=1.5,
    sample_rate_hz=100.0,
    seed=2026,
)

results = bench.compare(
    [sensor],
    traj,
    frame="enu",             # "enu" = champ externe pur ; "body" = inclinaisons drone + interférences UAV
    include_benchmarks=True, # ajoute automatiquement quspin_qtfm_gen2 & sensys_fgm3d_75
    seed=42,
)
print(format_comparison_table(results))
```

### Option B — Créer une sous-classe de `MagneticSensor` (idéal pour modèles avec état ou vectorisés)

```python
import numpy as np
from src.env import MagneticSensor

class FluxgateEquipeV1(MagneticSensor):
    def __init__(self, bias_nt=(2.0, -1.5, 1.0)):
        super().__init__(name="fluxgate_equipe_v1", output_type="vector")
        self.bias = np.asarray(bias_nt, dtype=np.float64)

    # Méthode point par point (fonctionne automatiquement sur un point ET sur un vol complet) :
    def read_point(self, b_field_nt: np.ndarray, t: float = 0.0, **context) -> np.ndarray:
        rng = context.get("rng") or np.random.default_rng()
        return b_field_nt + self.bias + rng.normal(0.0, 0.2, size=3)

    # Optionnel : surchargez read_batch(self, b_fields_nt, t_s=None, **context)
    # si votre modèle utilise une FFT, du bruit 1/f, un filtrage temporel ou doit être très rapide.
```

### Comprendre `frame="enu"` vs `frame="body"` et le tableau comparatif

- **`frame="enu"` (Champ externe pur) :** fournit à votre capteur le champ physique exact $\mathbf{B}_{\text{ENU}}$ **sans interférence drone**. Utile en premier lieu pour valider la physique propre de votre capteur (plancher de bruit, biais, zone morte, dérive thermique).
- **`frame="body"` (Monté sur drone) :** fournit à votre capteur le champ tourné dans le repère du drone **plus** les interférences permanentes, induites, par courants de Foucault et courant moteurs/ESC. Utile pour tester les performances réelles en vol et la compensation.
- **Lire les colonnes du tableau :**
  - `RMSE(in) nT` : erreur entre la lecture du capteur et le champ exact reçu en entrée (**erreur pure du capteur**).
  - `RMSE(ENU) nT` : erreur entre la lecture du capteur et le vrai champ externe Terre+mines (inclut les **interférences du drone** lorsque `frame="body"`).
  - `Bias nT` : décalage moyen par rapport au champ d'entrée.
  - `NaN %` : taux de décrochage (par ex. lorsqu'un OPM atomique passe dans sa zone morte axiale).

### Paramètres optionnels de `context` transmis automatiquement à votre capteur
Votre `read_point` / `read_batch` (ou fonction encapsulée avec des arguments nommés correspondants) reçoit automatiquement :
- `t` / `t_s` : horodatage(s) en secondes
- `sample_rate_hz` : fréquence d'échantillonnage en Hz (ex. `250.0`)
- `grad_norm_nt_per_m` : estimation du gradient magnétique spatial $|\partial B / \partial z|$ en `nT/m`
- `pos_enu` : position monde du capteur en ENU `[m]`
- `R_enu_to_body` : matrice de rotation `3 × 3` (ou `(N, 3, 3)`) de ENU vers le repère corps
- `rng` : générateur `np.random.Generator` dédié et reproductible

Voir [examples/plug_custom_sensor.py](examples/plug_custom_sensor.py) pour un script complet prêt à exécuter.

---

## 8. Guide pour la calibration, la compensation et la détection

### Tester la calibration en vol (OPM calibre le Fluxgate) et la compensation Tolles-Lawson

Utilisez `HybridSensorSuite` avec une trajectoire de manœuvre 3D (`generate_figure8_calibration_trajectory`) pour obtenir des flux OPM + Fluxgate synchronisés **ainsi que** les paramètres cachés exacts permettant de mesurer la précision de votre algorithme :

```python
from src.env import (
    DroneMagneticModel,
    DroneSimulator,
    FluxgateSensor,
    HybridSensorSuite,
    MagneticEnvironment,
    OPMSensor,
    UniformEarthField,
    generate_figure8_calibration_trajectory,
)

env = MagneticEnvironment(sources=[UniformEarthField.from_preset("paris_saclay")])
traj = generate_figure8_calibration_trajectory(duration_s=20.0, sample_rate_hz=250.0)

fg_bench = FluxgateSensor.sensys_fgm3d_75()
opm_bench = OPMSensor.quspin_qtfm_gen2()
suite = HybridSensorSuite(
    drone=DroneSimulator(DroneMagneticModel.typical_uav()),
    opm=opm_bench,
    fluxgate=fg_bench,
)
flight = suite.simulate_flight(env, traj, seed=2026)

# Signaux capteurs en entrée de votre algorithme de calibration / Tolles-Lawson :
b_opm = flight.opm.b_scalar_nt       # forme (N,)
b_fg = flight.fluxgate.b_vec_nt      # forme (N, 3)
esc_i = flight.trajectory.esc_current_a

# Vérité terrain pour évaluer votre algorithme :
true_A = fg_bench.calibration_matrix_A          # matrice affine 3x3 (gains + non-orthogonalité)
true_b = fg_bench.bias_vec_nt                   # vecteur de biais zéro [nT]
true_enu = flight.opm_platform.B_true_scalar_nt # vrai ||B_ENU|| non perturbé [nT]
# Chaque composante d'interférence drone est aussi accessible sur flight.opm_platform :
# .B_perm_body, .B_ind_body, .B_eddy_body, .B_esc_body
```

### Évaluer un détecteur de mines et tracer des courbes ROC ($P_d$ vs FAR)

```python
from src.data_pipeline.loader import load_catalog, load_field, load_ground_truth

field = load_field("v0")
targets = load_ground_truth("medium")   # "easy", "medium", ou "hard"
catalog = load_catalog()                # plages de moments dipolaires & stats Pawnee

# Positions et moments exacts des mines (pour compter vrais positifs et fausses alarmes) :
for mine in targets.mines:
    print(mine.target_id, mine.category, mine.pos_enu, f"||m||={mine.m_mag:.4f} A*m^2")
print(f"Nombre total d'objets de clutter : {len(targets.clutter)}")
```

Vous pouvez aussi faire varier la densité de clutter, l'altitude ou les classes de mines dynamiquement via `generate_scenario(difficulty="hard", b0_vec=field.B0_vec, clutter_density_per_m2=0.2, seed=...)`.

---

## 9. Utiliser les jeux de données réels (Pawnee Site 2 & USGS)

### Pawnee Site 2 (déjà extrait et prêt à l'emploi)
Les vols réels OSU / SPH Engineering à 1 m AGL sont déjà extraits dans `data/processed/` et chargeables en une ligne :
```python
from src.data_pipeline.loader import load_flight

opm_real = load_flight("pawnee_magnimbus_1m")  # clés : t_s, x_m, y_m, z_m, tmi_nt, tmi_anomaly_nt
fg_real = load_flight("pawnee_magdrone_1m")    # contient en plus b_vec_nt (N, 3)
```
Pour relancer l'extraction depuis les CSV bruts SPH :
```powershell
python Simulator/src/data_pipeline/extract_pawnee.py
```

### Fond géologique drone USGS (`field_v1_usgs.npz`)
1. Téléchargez le jeu ScienceBase `60945ae2d34e791692e6fd69` (CSV du vol drone + CSV de la station de base) dans `Simulator/data/raw/usgs/`.
2. Lancez l'extracteur automatisé (filtre l'altitude à ±2 m de la médiane, soustrait la dérive diurne, projette en ENU et sépare par filtre gaussien $\sigma = 1\text{ m}$ le fond géologique du bruit résiduel) :
   ```powershell
   python Simulator/src/data_pipeline/extract_usgs.py --survey Simulator/data/raw/usgs/<survey>.csv --base Simulator/data/raw/usgs/<base>.csv
   ```
3. Une fois généré, basculez n'importe quel script vers le fond réel USGS en passant `--field v1` ou `load_field("v1")`.

### Régénérer la carte mock `v0` ou les scénarios vérité terrain
```powershell
python Simulator/src/data_pipeline/extract_igrf.py        # régénère field_v0_mock.npz
python Simulator/src/data_pipeline/generate_scenarios.py  # régénère gt_easy/medium/hard.csv
```

---

## 10. Dépannage et bonnes pratiques Git

- **`ModuleNotFoundError: No module named 'src'`**
  - Exécutez vos commandes via `cd Simulator` puis `python -m ...`, ou lancez directement un des scripts dans `src/viz/`, `examples/`, `tests/` ou `src/data_pipeline/`. Pour un nouveau script personnel hors de `Simulator/src/`, lancez-le depuis `Simulator/` ou définissez `$env:PYTHONPATH = "Simulator"` en PowerShell.
- **`matplotlib is required for src/viz scripts`**
  - Lancez `pip install matplotlib` dans votre environnement Python 3.12.
- **Aucune fenêtre de graphique ne s'ouvre**
  - Ajoutez l'option `--show` (sans `--show`, le script enregistre directement un fichier `.png` sans bloquer l'exécution).
- **VS Code sélectionne le mauvais interpréteur Python**
  - Cliquez sur la version de Python en bas à droite de VS Code → choisissez **Python 3.12**.
- **Checklist Git avant d'ouvrir une Pull Request**
  - Ne jamais commiter de fichiers dans `Simulator/data/raw/` (déjà ignoré par `Simulator/.gitignore`).
  - Garder `Simulator/data/processed/` léger (`< 5 Mo` au total).
  - Ne jamais importer `matplotlib` dans `Simulator/src/env/` (vérifié automatiquement par `test_phase1_earth.py`).
  - Lancer `cd Simulator; python -m unittest discover -s tests -v` et vérifier que les 29 tests passent avant de pousser !
