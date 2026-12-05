# Données magnétiques pour le modèle de Sacha

Le générateur appelle `campagne_capteurs.simuler` pour chaque terrain. Il enregistre les deux lectures instrumentales, leur couverture spatiale et les centres annotés des mines et des débris. Le notebook charge ces exemples dans PyTorch.

## Étude de détection et de fusion

[Le notebook de détection](detection_fusion_sacha.ipynb) embarque le simulateur, le générateur de campagnes par paliers, les modèles, l’entraînement avec reprise, la calibration et les évaluations. Ses sorties enregistrées comprennent les comparaisons, les courbes et une démonstration à partir de mesures numériques. Le fichier peut être exécuté seul dans un noyau Jupyter.

Le mode rapide utilise 128 scènes d’entraînement. Le mode complet compare trois initialisations et peut aller jusqu’à 16 000 scènes d’entraînement. Le budget publié dans le carnet utilise le mode complet avec un plafond de 512. Pour le reproduire depuis ce dossier, lancer la commande suivante dans l’environnement PyTorch choisi.

```bash
QDEF_MODE=complet QDEF_PLAFOND_TRAIN=512 jupyter lab detection_fusion_sacha.ipynb
```

Les mêmes réglages peuvent être modifiés dans les cellules de configuration, y compris sous Windows. La campagne à 16 000 terrains utilise une graine indépendante de celle à 512. Pour réserver de nouveaux terrains à une campagne ultérieure, définir `QDEF_GRAINE_CAMPAGNE`. Les cartes, checkpoints, décisions de validation et résultats sont enregistrés sous `donnees/etude_sacha/` par défaut. `QDEF_SORTIE` permet de choisir un autre disque. Le générateur appelé par le carnet est aussi disponible dans [generer_experience.py](generer_experience.py).

## Démarrer dans Jupyter

Depuis la racine du dépôt, avec Python 3.10 ou plus récent, utiliser l’environnement PyTorch prévu pour la machine GPU.

```bash
cd "Capteur quantique/modele-sacha"
python -m pip install -r requirements.txt
jupyter lab preparer_donnees.ipynb
```

Exécuter le carnet avec ce même environnement comme noyau. Le profil `apercu` prépare 30 terrains, affiche les signaux et les annotations, puis transfère un premier lot PyTorch sur CUDA si disponible. Le profil `production` prépare **20 000 terrains indépendants**. Dans la première cellule, régler `PROFIL`, `RACINE_DONNEES` et `PROCESSUS`. La variable d’environnement `QDEF_DONNEES` peut également désigner le disque de stockage. [Ouvrir le notebook](preparer_donnees.ipynb)

| Profil | Entraînement | Validation | Test | Terrains sans mine |
|---|---:|---:|---:|---:|
| Aperçu | 24 | 3 | 3 | 5 / 1 / 1 |
| Production | 16 000 | 2 000 | 2 000 | 3 200 / 400 / 400 |

## Génération sur une machine de calcul

La même campagne peut tourner depuis un terminal, indépendamment de la session Jupyter.

```bash
python -u generer.py --sortie donnees/production --terrains 20000 --par-lot 32 --processus 8
```

Le simulateur NumPy utilise les CPU. Chaque processus écrit un fichier HDF5 à la fois et ne garde en mémoire que les données d’un terrain en cours de simulation. Le GPU intervient lors de l’entraînement. La génération affiche le nombre de terrains publiés et le débit. Les fichiers HDF5 de l’aperçu occupent environ **22,5 Mo pour 30 terrains**. À format identique, cela donne un ordre de grandeur de **15 Go pour 20 000 terrains** avec les points d’origine.

Relancer la même commande reprend les lots manquants, même avec un nombre de processus différent. Un lot terminé est publié par renommage atomique. Le manifeste enregistre la configuration, les versions Python, NumPy et pandas, les empreintes du simulateur et la composition finale des partitions. Pour changer le volume, le format des lots ou les paramètres physiques, utiliser un autre dossier de sortie. Pour déplacer un jeu terminé sur la machine GPU, copier le dossier complet avec son `manifeste.json` et ses trois sous-dossiers. Régler ensuite `GENERER = False` dans le carnet pour charger directement ce jeu.

## Contenu d’un terrain

| Donnée | Convention |
|---|---|
| `image[0]` | Module mesuré par le capteur atomique moins sa référence, en nT. |
| `image[1]` | Composante verticale mesurée par le capteur NV moins la composante verticale du fond de référence, en nT. |
| `image[2]` | Couverture. Un pixel vaut 1 s’il a reçu au moins une mesure, 0 ailleurs. |
| `objets` | Une ligne par objet avec son identifiant, son type, le booléen `mine` et ses coordonnées `x, y, z` en mètres. Le `z` est celui du centre magnétique dans le catalogue du simulateur. |
| `points` | Fenêtres successives en ordre d’acquisition avec la ligne, la date de fin, la position et les deux lectures absolues. `conserver_points` contrôle leur sauvegarde. |
| `scenario` | Paramètres et graines du terrain, du sol, du vol et des capteurs. |

La configuration fournie couvre **4 m × 3 m** au pas image de **5 cm**, soit **61 lignes × 81 colonnes**. Le premier pixel est au sud-ouest. Chaque lecture rejoint le nœud le plus proche en coordonnées physiques. Les lectures d’un même pixel sont moyennées. Une bande non survolée garde deux valeurs nulles et un masque à zéro. Cette convention distingue une absence de mesure d’une anomalie mesurée à zéro. Les cibles peuvent se trouver entre deux passages du drone.

Les coordonnées de vol sont les positions simulées exportées par la campagne conjointe. Seules les colonnes instrumentales alimentent les deux canaux de signal. La sélection des entrées est définie dans [cartes.py](cartes.py).

## Composition et chargement

Le tirage réserve 20 % de terrains sans mine dans chaque partition, arrondis à l’entier le plus proche. Les autres terrains contiennent au moins une mine. Le sol, la direction du serpentin, le nombre de débris et leur regroupement varient indépendamment du statut avec ou sans mine. Les deux capteurs partagent le même vol. Le protocole NV du profil fourni est Ramsey. Les choix de distribution et les réglages de la campagne se modifient dans [configuration.json](configuration.json).

```python
from torch.utils.data import DataLoader
from donnees import TerrainsMagnetiques, assembler_lot

train = TerrainsMagnetiques("donnees/production", "train")
chargeur = DataLoader(train, batch_size=32, shuffle=True, num_workers=4,
                      pin_memory=True, collate_fn=assembler_lot)
images, cibles = next(iter(chargeur))
```

Le chargeur lit les images à la demande. `images` a la forme `[B, 3, H, W]` en `float32`. Pour chaque terrain, `cibles[i]["mines_xyz_m"]` donne un tenseur `[N, 3]`, y compris `[0, 3]` pour un négatif. `masque_centres` donne la cible binaire `[1, H, W]`. Les types et les coordonnées des débris sont également disponibles. Les coordonnées par objet permettent de compter individuellement les mines retrouvées ou manquées. `train.points(i)` et `train.scenario(i)` donnent accès au tirage d’origine.

Les tests de projection spatiale, de conservation des annotations et de reprise s’exécutent depuis ce dossier avec `python -m unittest test_pipeline`.
