# Générer et rejouer des essais de magnétométrie NV

Un **tirage** correspond à un terrain, un sol, un vol et une variation temporelle du champ terrestre. Tu peux simuler plusieurs lectures NV de ce même tirage. Cela permet de comparer Ramsey et Relais sur exactement le même champ, ou de répéter une lecture en changeant uniquement le bruit de photons.

## 1. Choisir ce qui change entre deux essais

| Pour étudier… | À modifier | À garder identique |
|---|---|---|
| Un nouveau terrain | `seed` | La zone et les réglages de génération pour comparer des terrains de même distribution |
| L’effet de la hauteur | `h`, en mètres au-dessus du sol | Les graines du terrain et du sol, le trajet horizontal et les paramètres NV |
| L’intensité du fond géologique | `sigma_sol_nT` | `seed_sol`, la hauteur et les paramètres de texture |
| Une autre réalisation du même type de sol | `seed_sol` | `sigma_sol_nT`, `hurst_sol`, `echelle_max_sol`, `h_ref_sol` |
| La dispersion du comptage | La graine passée à `estimer_bz(..., rng=...)` | Le triplet déjà généré, la méthode et le diamant |

Pour un jeu de données ML, regroupe les variantes d’un même terrain dans le même lot d’entraînement, de validation ou de test. Ainsi, deux cartes du même terrain à des hauteurs différentes ne se retrouvent pas de part et d’autre de l’évaluation.

## 2. Exemple exécutable de campagne

Place ce code à côté de `capteur_nv.py`, avec les modules de scénario dans le sous-dossier `Champ_mag`, comme dans le dépôt. L’exemple reprend les réglages de `test.py` (3 m/s, fenêtre de 1 ms et 1 % de NV imparfaits). Chaque dossier contient les paramètres effectifs, les graines, le champ de référence, les coordonnées des mesures et les annotations du même tirage.

```python
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "Champ_mag"))
from champ import b0_vecteur
from champ_par_ligne import REGLAGES, champ_par_ligne
from scenario import PARAMETRES_PAR_DEFAUT, VERSION
from capteur_nv import PARAMETRES, estimer_bz

campagne = 2026
for numero in range(10):
    # Le numéro identifie le tirage même si on relance seulement le numéro 7.
    sequence = np.random.SeedSequence([campagne, numero])
    graines = dict(zip(("seed", "seed_sol", "seed_vol", "seed_externe", "seed_nv"),
                       map(int, sequence.generate_state(5))))
    scenario = {**PARAMETRES_PAR_DEFAUT, **REGLAGES, "v": 3.0, "fs": 4000.0}
    scenario.update({k: graines[k] for k in ("seed", "seed_sol", "seed_vol", "seed_externe")})
    fond_nt = 1e9 * b0_vecteur(scenario["F_nT"], scenario["inclinaison_deg"],
                               scenario["declinaison_deg"])
    nv = {**PARAMETRES, "budget_s": 0.001, "cadence_hz": 1000.,
          "proportion_imparfaits": 0.01, "b_ref_nt": float(fond_nt[2])}
    config = dict(campagne=campagne, numero=numero, version_scenario=VERSION,
                  scenario=scenario, nv=nv, methode="Relais", N_nv=990_000,
                  reference_vect_nt=fond_nt.tolist(), seed_nv=graines["seed_nv"],
                  pas_carte_m=0.05)
    dossier = Path("campagnes") / str(campagne) / f"{numero:04d}"
    dossier.mkdir(parents=True, exist_ok=False)
    (dossier / "parametres.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    lignes, carte, mines = champ_par_ligne(scenario, pas_carte_m=config["pas_carte_m"])
    rng = np.random.default_rng(config["seed_nv"])
    blocs = []
    for ligne in lignes:
        if not ligne:
            continue
        bz = estimer_bz([ligne], config["methode"], nv, config["N_nv"],
                        reference_vect_nt=fond_nt, rng=rng)
        # Ici cadence_hz × budget_s = 1, donc une fenêtre démarre à chaque période.
        t = np.array([m.t_s for m in ligne])
        centres = t[0] + (np.arange(len(bz)) + 0.5) * nv["budget_s"]
        xyz = np.array([m.position_m for m in ligne])
        positions = [np.interp(centres, t, axe) for axe in xyz.T]
        blocs.append(np.column_stack((centres, *positions, bz)))
    np.savez_compressed(dossier / "cartes.npz", X_m=carte.X_m, Y_m=carte.Y_m,
                        h_m=carte.h_m, B_nT=carte.B_nT, B_total_nT=carte.B_total_nT,
                        mines_xyz_m=mines)
    np.savetxt(dossier / "mesures.csv", np.vstack(blocs), delimiter=",",
               header="t_s,x_m,y_m,z_m,Bz_mesure_nT", comments="")
```

**Pour rejouer un tirage**, charge son JSON avec `json.loads`, passe `config["scenario"]` et `config["pas_carte_m"]` à `champ_par_ligne`, puis reprends la boucle de lecture avec les valeurs NV du JSON. Initialise le générateur de photons une seule fois avant la première ligne. Pour reproduire les valeurs à l’identique, conserve aussi la révision du code, le catalogue des objets et la version de NumPy. Le nom de dossier distinct évite d’écraser une campagne existante.

## 3. Paramètres du scénario

### Géométrie et distances

| Paramètre | Signification pratique |
|---|---|
| `zone` | Bornes en mètres dans l’ordre `[xmin, xmax, ymin, ymax]`. |
| `espacement_min` | Distance horizontale minimale entre les objets lors du placement aléatoire. Les distances obtenues peuvent être supérieures. Si les objets ne tiennent plus dans la zone, le générateur signale l’échec. |
| `disposition`, `n_mines`, `types_mines`, `n_debris` | Distribution spatiale (`"aleatoire"` ou `"rangees"`), effectifs et familles simulées. Les débris contribuent au champ et sont exclus du tableau des positions des mines. |
| Profondeur | Tirée dans la plage du catalogue de `mines.py` pour chaque type. Le scénario fourni expose les coordonnées finales avec `z = -profondeur`. Une nouvelle plage de profondeur demande une modification du catalogue. |
| `h` | Hauteur nominale du capteur au-dessus du sol, en mètres. À la verticale d’un objet enfoui à la profondeur positive `d`, la séparation verticale nominale vaut `h + d`. |
| `facteur_Q` | Multiplie le rapport de magnétisation rémanente du catalogue. Zéro donne la contribution induite seule. |

### Sol et champ terrestre

Le « type de sol » est décrit par une texture magnétique synthétique. Le modèle associe un écart-type et des échelles spatiales à cette texture. L’attribution d’un nom géologique comme *argile* ou *granite* demanderait des données de calibration.

- `sigma_sol_nT` règle l’écart-type géologique en nT à la hauteur `h_ref_sol` (m). Zéro désactive le sol. Pour un essai d’amplitude, garde la même graine et compare par exemple 0, 1 et 2 nT. Ces valeurs sont des hypothèses de simulation.
- `hurst_sol` règle la rugosité. Une valeur plus petite donne davantage de détails fins. `echelle_max_sol` (m) borne les grandes structures spatiales. `seed_sol` sélectionne leur réalisation. La hauteur du capteur atténue les détails fins.
- `F_nT`, `inclinaison_deg` et `declinaison_deg` fixent le vecteur terrestre. Recalcule `reference_vect_nt` après toute modification, comme dans l’exemple.
- `amplitude_diurne_nT`, `heure_debut_h`, `sigma_pulsations_nT`, `tau_pulsations_s` et `seed_externe` règlent les variations temporelles. Elles affectent les lignes horodatées. La carte pleine représente le champ spatial à hauteur fixe. `fs_base` (Hz) et `sigma_base_nT` règlent la station de base, disponible via le scénario.

### Vol et échantillonnage

- `v` (m/s) et `fs` (Hz) donnent le pas des échantillons d’entrée sur une ligne droite, `v/fs`. `espacement` (m) est la distance entre lignes de vol. `direction` accepte `"NS"` ou `"EO"`. `debord` (m) prolonge chaque ligne et `duree_demi_tour` (s) sépare deux lignes.
- `sigma_h` et `tau_h` règlent les fluctuations de hauteur réelle. `sigma_alti` et `biais_alti` affectent l’altitude mesurée. `sigma_xy` et `tau_xy` règlent l’erreur horizontale. Les amplitudes spatiales sont en mètres et les temps de corrélation en secondes. Garde `seed_vol` fixe pour comparer des réglages.
- Le `champ_par_ligne.py` actuel renseigne `position_m` avec les positions **vraies**. Les colonnes `x_mes, y_mes, z_mes` de `scenario.py` servent aux essais de géoréférencement avec erreur de mesure.
- `pas_carte_m` fixe le pas de la grille de référence. L’argument se passe à `champ_par_ligne`, en dehors du dictionnaire du scénario. Affiner cette grille augmente la taille de l’image, tandis que le nombre de lectures NV dépend du calendrier du capteur.

## 4. Paramètres du capteur NV

| Réglage | Effet dans la simulation |
|---|---|
| `methode` | `"Ramsey"` ou `"Relais"`, argument de `estimer_bz`. Pour comparer les deux, réutilise le même triplet et conserve le budget de fenêtre. |
| `N_nv`, `proportion_imparfaits` | `N_nv` compte les centres **alignés**. Pour un million au total et 1 % d’imperfection, utilise `990_000` et `0.01`. Pour faire varier la proportion à effectif total fixé, recalcule `N_nv = round(N_total * (1 - proportion))`. `None` sélectionne le modèle aligné. |
| `budget_s`, `cadence_hz` | Durée d’une estimation et grille des départs de fenêtres. La période entre départs correspond au premier multiple de `1/cadence_hz` qui couvre la fenêtre. À 3 m/s et 1 ms, une fenêtre couvre 3 mm le long du trajet. |
| `tau_s`, `preparation_s`, `lecture_s`, `fractions_relais` | Durée d’interrogation, temps de préparation, porte optique et instants d’arrêt relatifs du Relais. Le budget doit contenir au moins un groupe complet. Si tu modifies la porte optique, revois aussi les photons détectés par lecture. |
| `f0_photons`, `f1_photons` | Moyennes de photons détectés pour un NV dans les deux états. Leur différence fixe le contraste de lecture. |
| `t2_ramsey_s`, `t2_echo_s`, `visibilite_initiale`, `exposant` | Déterminent la perte de contraste au fil de l’interrogation. À ajuster à la cohérence mesurée sur l’ensemble de NV. |
| `theta_rad`, `b_ref_nt`, `reference_vect_nt` | Phase de lecture et champ autour duquel l’estimation est linéarisée. La valeur usuelle du notebook est π/2. Pour les orientations imparfaites, fournis le vecteur de référence complet en nT. |
| `avec_comptage`, `rng` | `False` donne la reconstruction moyenne. `True` tire les photons par lecture. Modifier uniquement `seed_nv` permet d’estimer la dispersion de comptage à champ identique. La répartition des axes minoritaires a sa propre graine interne, fixée à 2026 dans ce parcours. |

Le modèle utilise aussi les constantes `D_HZ`, `ZEEMAN_HZ_NT` et `GAMMA`. Elles décrivent la transition et le couplage magnétique. `longueur` appartient au générateur synthétique historique. Avec les lignes du scénario, leurs horodatages déterminent la durée disponible. `tolerance_stabilite_nt` sert au diagnostic du champ lent.

**Lecture des fichiers.** Dans `cartes.npz`, `B_nT[..., 2]` donne le champ vertical de référence sur la grille. Dans `mesures.csv`, `Bz_mesure_nT` est la lecture simulée du capteur au voisinage du centre de chaque fenêtre. Les positions exactes `mines_xyz_m` servent d’annotations. Pour évaluer un modèle destiné aux mesures NV, utilise comme entrée les mesures disponibles à l’inférence et conserve la carte de référence pour l’évaluation.