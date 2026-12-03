"""Génère des terrains indépendants avec le simulateur du dépôt, un lot HDF5 à la fois."""

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

if __name__ == "__main__":
    # Chaque processus simule un terrain. Éviter un autre pool BLAS par processus.
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                     "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[variable] = "1"

import h5py
import numpy as np
import pandas as pd
from filelock import FileLock

from cartes import CANAUX, COLONNES_POINTS, carte_striee, grille, table_objets

ICI = Path(__file__).resolve().parent
CAPTEUR = ICI.parent
sys.path.insert(0, str(CAPTEUR))
from campagne_capteurs import d_atomique, d_champ, d_nv, simuler

PARTITIONS = ("train", "val", "test")
FORMAT = 1
COMPRESSION = dict(compression="gzip", compression_opts=1, shuffle=True, fletcher32=True)


def valider_configuration(cfg):
    attendues = {"champ", "atomique", "nv", "tirages_champ", "effectifs_m16", "effectifs_grosses",
                 "fraction_sans_mine", "pas_image_m", "conserver_points"}
    if set(cfg) != attendues:
        raise ValueError(f"Clés manquantes ou inconnues dans la configuration : {set(cfg) ^ attendues}")
    for groupe, defauts in (("champ", d_champ), ("atomique", d_atomique), ("nv", d_nv),
                             ("tirages_champ", d_champ)):
        cles = set(cfg[groupe])
        reservees = {"seed", "seed_sol", "seed_vol", "seed_externe", "graine", "n_m16", "n_grosses"}
        if groupe == "tirages_champ":
            reservees.add("zone")  # dimensions communes à tout le jeu
        invalides = (cles - defauts.keys()) | (cles & reservees)
        if invalides:
            raise ValueError(f"Réglages inconnus ou réservés dans {groupe} : {invalides}")
    for cle, valeurs in cfg["tirages_champ"].items():
        if not isinstance(valeurs, list) or not valeurs:
            raise ValueError(f"Une liste non vide est attendue pour {cle}.")
    for cle in ("effectifs_m16", "effectifs_grosses"):
        if not cfg[cle] or any(type(k) is not int or k < 0 for k in cfg[cle]):
            raise ValueError(f"{cle} doit contenir des entiers positifs ou nuls.")
    if not 0 <= cfg["fraction_sans_mine"] <= 1 or type(cfg["conserver_points"]) is not bool:
        raise ValueError("Vérifier fraction_sans_mine et conserver_points.")
    if cfg["fraction_sans_mine"] < 1 and max(cfg["effectifs_m16"]) + max(cfg["effectifs_grosses"]) == 0:
        raise ValueError("Les effectifs autorisés doivent permettre un terrain avec mine.")


def creer_manifeste(cfg, nombre, graine, par_lot):
    valider_configuration(cfg)
    if nombre < 3 or par_lot < 1 or not 0 <= graine < 2**32:
        raise ValueError("Prévoir au moins trois terrains, un lot positif et une graine sur 32 bits.")
    evaluation = max(1, (nombre + 5) // 10)
    zone = cfg["champ"].get("zone", d_champ["zone"])
    sources = [Path(__file__), ICI / "cartes.py", CAPTEUR / "campagne_capteurs.py",
               CAPTEUR / "capteur_atomique.py", CAPTEUR / "capteur_nv.py"]
    sources += [CAPTEUR / "Champ_mag" / f"{module}.py" for module in
                ("champ", "champ_par_ligne", "mines", "scenario", "sol", "externe", "trajectoire")]
    empreintes = {str(p.relative_to(CAPTEUR)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    manifeste = dict(format=FORMAT, configuration=cfg, graine=graine, par_lot=par_lot,
                     partitions=dict(train=nombre - 2 * evaluation, val=evaluation, test=evaluation),
                     grille=grille(zone, cfg["pas_image_m"]), canaux=list(CANAUX), sources=empreintes,
                     python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__)
    contenu = json.dumps(manifeste, sort_keys=True).encode()
    manifeste["signature"] = hashlib.sha256(contenu).hexdigest()
    return manifeste


def parametres_terrain(cfg, graine, partition, numero, sans_mine):
    # Les bits hauts identifient le terrain et la source, les bits bas la campagne.
    ident = 3 * numero + PARTITIONS.index(partition)
    graines = [((8 * ident + source) << 32) | graine for source in range(7)]
    rng = np.random.default_rng(graines[0])
    champ = cfg["champ"].copy()
    for cle, choix in sorted(cfg["tirages_champ"].items()):
        champ[cle] = choix[rng.integers(len(choix))]
    m16, grosses = 0, 0
    if not sans_mine:
        couples = [(a, b) for a in cfg["effectifs_m16"] for b in cfg["effectifs_grosses"] if a + b]
        m16, grosses = couples[rng.integers(len(couples))]
    champ.update(n_m16=m16, n_grosses=grosses, seed=graines[1], seed_sol=graines[2],
                 seed_vol=graines[3], seed_externe=graines[4])
    return champ, dict(cfg["atomique"], graine=graines[5]), dict(cfg["nv"], graine=graines[6])


def ecrire_terrain(groupe, manifeste, partition, numero, sans_mine):
    cfg = manifeste["configuration"]
    parametres = parametres_terrain(cfg, manifeste["graine"], partition, numero, sans_mine)
    tirage = simuler(*parametres)
    mesures, objets = tirage["mesures"], table_objets(tirage["objets"])
    p = tirage["parametres"]
    refs = [p["atomique"]["reference_nt"], p["reference_vect_nt"][2]]
    image = carte_striee(mesures, refs, manifeste["grille"])
    groupe.create_dataset("image", data=image, **COMPRESSION)
    groupe.create_dataset("objets", data=objets)
    groupe.attrs["scenario"] = json.dumps(dict(parametres=p, graines=tirage["graines"]))
    if cfg["conserver_points"]:
        points = mesures[list(COLONNES_POINTS)].to_records(index=False, column_dtypes={"ligne": "<i4"})
        groupe.create_dataset("points", data=points, **COMPRESSION)
    return Counter(terrains=1, mines=p["n_mines"], debris=p["n_debris"],
                   sans_mine=int(p["n_mines"] == 0),
                   sans_mine_avec_debris=int(p["n_mines"] == 0 and p["n_debris"] > 0))


def planifier(manifeste, sortie):
    for code, partition in enumerate(PARTITIONS):
        nombre = manifeste["partitions"][partition]
        rng = np.random.default_rng([manifeste["graine"], code, 731])
        vides = np.zeros(nombre, dtype=bool)
        compte = int(np.floor(nombre * manifeste["configuration"]["fraction_sans_mine"] + 0.5))
        vides[rng.choice(nombre, compte, replace=False)] = True
        for debut in range(0, nombre, manifeste["par_lot"]):
            fichier = sortie / partition / f"{debut:07d}.h5"
            yield fichier, partition, debut, vides[debut:debut + manifeste["par_lot"]].tolist()


def bilan_existant(lot, signature):
    fichier, partition, debut, vides = lot
    if not fichier.exists():
        return None
    try:
        with h5py.File(fichier, "r") as f:
            if f.attrs["signature"] != signature:
                raise RuntimeError(f"Ce lot appartient à une autre génération : {fichier}")
            bilan = json.loads(f.attrs["bilan"])
            if (f.attrs["partition"] == partition and f.attrs["debut"] == debut
                    and bilan["terrains"] == len(vides) == len(f)):
                return bilan
    except (OSError, KeyError, ValueError):
        pass  # Lot tronqué ou incomplet. Le fichier publié sera remplacé après régénération.
    return None


def ecrire_lot(lot, manifeste):
    fichier, partition, debut, vides = lot
    temporaire = fichier.with_suffix(f".{os.getpid()}.part")
    bilan = Counter()
    try:
        with h5py.File(temporaire, "w") as f:
            f.attrs.update(signature=manifeste["signature"], partition=partition, debut=debut)
            for numero, vide in enumerate(vides, start=debut):
                try:
                    bilan.update(ecrire_terrain(f.create_group(str(numero)), manifeste, partition, numero, vide))
                except Exception as erreur:
                    raise RuntimeError(f"Échec du terrain {partition}/{numero} : {erreur}") from erreur
            f.attrs["bilan"] = json.dumps(bilan)
        temporaire.replace(fichier)
    finally:
        temporaire.unlink(missing_ok=True)
    return partition, bilan


def lots_paralleles(lots, manifeste, processus):
    # Un travail en vol par processus. Une interruption laisse les lots publiés exploitables.
    a_faire = iter(lots)
    with ProcessPoolExecutor(max_workers=processus, mp_context=multiprocessing.get_context("spawn")) as pool:
        actifs = {pool.submit(ecrire_lot, lot, manifeste) for _, lot in zip(range(processus), a_faire)}
        while actifs:
            finis, actifs = wait(actifs, return_when=FIRST_COMPLETED)
            for futur in finis:
                yield futur.result()
                suivant = next(a_faire, None)
                if suivant is not None:
                    actifs.add(pool.submit(ecrire_lot, suivant, manifeste))


def publier_manifeste(chemin, manifeste, **etat):
    temporaire = chemin.with_suffix(".tmp")
    temporaire.write_text(json.dumps(dict(manifeste, **etat), indent=2, ensure_ascii=False) + "\n",
                          encoding="utf-8")
    temporaire.replace(chemin)


def generer(sortie, manifeste, processus):
    if processus < 1:
        raise ValueError("Le nombre de processus doit être positif.")
    sortie.mkdir(parents=True, exist_ok=True)
    chemin = sortie / "manifeste.json"
    with FileLock(str(sortie / ".generation.lock"), timeout=0):
        ancien = json.loads(chemin.read_text(encoding="utf-8")) if chemin.exists() else {}
        if ancien and ancien.get("signature") != manifeste["signature"]:
            raise ValueError("La configuration, le volume ou le simulateur a changé. Choisir un autre dossier de sortie.")
        if not ancien and any(sortie.glob("*/*.h5")):
            raise ValueError("Le dossier contient déjà des lots HDF5 sans manifeste de génération.")
        for partition in PARTITIONS:
            (sortie / partition).mkdir(exist_ok=True)
        bilans = {p: Counter() for p in PARTITIONS}
        restants = []
        for lot in planifier(manifeste, sortie):
            bilan = bilan_existant(lot, manifeste["signature"])
            if bilan is None:
                restants.append(lot)
            else:
                bilans[lot[1]].update(bilan)
        total = sum(manifeste["partitions"].values())
        deja = sum(b["terrains"] for b in bilans.values())
        print(f"{deja}/{total} terrains déjà disponibles dans {sortie}", flush=True)
        if restants:
            publier_manifeste(chemin, manifeste, complet=False)
            debut = time.monotonic()
            termines = 0
            if processus == 1:
                resultats = (ecrire_lot(lot, manifeste) for lot in restants)
            else:
                resultats = lots_paralleles(restants, manifeste, min(processus, len(restants)))
            for partition, bilan in resultats:
                bilans[partition].update(bilan)
                termines += bilan["terrains"]
                debit = termines / max(time.monotonic() - debut, 1e-6)
                print(f"{deja + termines}/{total} terrains · {debit:.2f} terrain/s", flush=True)
        if restants or not ancien.get("complet"):
            publier_manifeste(chemin, manifeste, complet=True, bilan=bilans)
        return bilans


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sortie", required=True, type=Path, help="Dossier du jeu généré")
    parser.add_argument("--config", type=Path, default=ICI / "configuration.json")
    parser.add_argument("--terrains", type=int, default=20_000, help="Volume total, réparti à 80/10/10")
    parser.add_argument("--graine", type=int, default=2026)
    parser.add_argument("--par-lot", type=int, default=32, help="Terrains par fichier HDF5")
    parser.add_argument("--processus", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    manifeste = creer_manifeste(cfg, args.terrains, args.graine, args.par_lot)
    bilans = generer(args.sortie.resolve(), manifeste, args.processus)
    for partition, bilan in bilans.items():
        print(f"{partition} : {bilan['terrains']} terrains, {bilan['sans_mine']} sans mine, "
              f"{bilan['mines']} mines et {bilan['debris']} débris")


if __name__ == "__main__":
    main()
