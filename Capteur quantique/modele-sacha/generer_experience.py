"""Campagne instrumentale pour la comparaison de détecteurs. Entrée CLI : plan JSON."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
import tempfile
import time

if __name__ == "__main__":
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = "1"

import numpy as np
import pandas as pd
from filelock import FileLock

ICI = Path(__file__).resolve().parent
sys.path.insert(0, str(ICI.parent))
from campagne_capteurs import simuler
from cartes import grille, pixels_xy

PARTS = ("train", "selection", "calibration", "test", "decale", "demo")
MODULES = ["campagne_capteurs.py", "capteur_atomique.py", "capteur_nv.py"] + [
    "Champ_mag/" + m + ".py" for m in ("champ", "champ_par_ligne", "externe", "mines", "scenario", "sol", "trajectoire")]


def distributions():
    return dict(zone=[0., 4., 0., 3.], pas_m=0.05, fraction_vide=0.25,
                terrain=dict(h=[0.45, 0.55, 0.65], espacement=[0.10, 0.15], sigma_sol_nT=[0.5, 2., 5., 10.],
                             n_debris=[0, 3, 8, 15]),
                decale=dict(h=[0.80, 0.95], espacement=[0.20, 0.25], sigma_sol_nT=[12., 18.],
                            n_debris=[8, 15, 20]),
                commun=dict(direction=["NS", "EO"], v=[2.5, 3.0], hurst_sol=[0.1, 0.2, 0.3],
                            regroupement_debris=[False, True], sigma_h=[0., 0.015],
                            amplitude_diurne_nT=[0., 12.], sigma_pulsations_nT=[0., 0.35]),
                atomique=dict(bruit_rose_pt=[0.5, 1.5, 3.0], photocourant_a=[3.5e-6, 5.05e-6]),
                nv=dict(N_total=[600000, 1000000], proportion_imparfaits=[0.005, 0.02], methode=["Ramsey"]),
                n_m16=[0, 1, 2, 3], n_grosses=[0, 1, 2, 3, 4, 5],
                etats=["nominal", "nominal", "nominal", "atomique_bruite", "nv_bruite", "lacune", "perte_capteur"],
                bruit_add_nT=[1.5, 4.0], derive_nT=[-3., 3.], fraction_lacune=[0.15, 0.40])


def signature(plan):
    codes = [ICI / "generer_experience.py", ICI / "cartes.py"] + [ICI.parent / f for f in MODULES]
    h = hashlib.sha256(json.dumps([plan, sys.version.split()[0], np.__version__, pd.__version__],
                                  sort_keys=True).encode())
    for p in codes:
        h.update(p.read_bytes())
    return h.hexdigest()


def choix(d, rng):
    return {k: v[int(rng.integers(len(v)))] for k, v in sorted(d.items())}


def projeter(points, valeurs, valides, geo):
    """Moyenne de chaque capteur sur ses seuls points valides dans la grille commune."""
    x, y = points[["x_m", "y_m"]].to_numpy().T
    xmin, xmax, ymin, ymax = geo["zone"]
    dedans = (x >= xmin-1e-8) & (x <= xmax+1e-8) & (y >= ymin-1e-8) & (y <= ymax+1e-8)
    ix, iy = pixels_xy(x, y, geo)
    h, w = geo["hauteur"], geo["largeur"]
    indices = iy * w + ix
    image = np.zeros((4, h*w), np.float32)
    for j in range(2):
        ok = dedans & valides[:, j] & np.isfinite(valeurs[:, j])
        nb = np.bincount(indices[ok], minlength=h*w)
        somme = np.bincount(indices[ok], weights=valeurs[ok, j], minlength=h*w)
        couvert = nb > 0
        image[j, couvert] = somme[couvert] / nb[couvert]
        image[2+j] = couvert
    return image.reshape(4, h, w)


def un_terrain(plan, part, indice, vide, geo):
    cfg = plan["physique"]
    ident = 6*indice + PARTS.index(part)
    seeds = [((8*ident+j) << 32) | plan["graine"] for j in range(8)]
    rng = np.random.default_rng(seeds[0])
    domaine = cfg["decale" if part == "decale" else "terrain"]
    c = dict(zone=cfg["zone"], espacement_min=0.5, **choix(cfg["commun"], rng), **choix(domaine, rng))
    couples = [(a,b) for a in cfg["n_m16"] for b in cfg["n_grosses"] if a+b > 0]
    a,b = (0,0) if vide else couples[int(rng.integers(len(couples)))]
    c.update(n_m16=a, n_grosses=b, seed=seeds[1], seed_sol=seeds[2], seed_vol=seeds[3], seed_externe=seeds[4])
    at = dict(choix(cfg["atomique"], rng), graine=seeds[5])
    nv = dict(choix(cfg["nv"], rng), graine=seeds[6])
    r = simuler(c, at, nv)
    m, p, objs = r["mesures"], r["parametres"], r["objets"]
    refs = [p["atomique"]["reference_nt"], p["reference_vect_nt"][2]]
    vals = m[["module_atomique_nT","Bz_nv_nT"]].to_numpy(copy=True) - refs
    valid = np.ones_like(vals, dtype=bool)
    instrument = np.random.default_rng(seeds[7])
    etat = str(instrument.choice(cfg["etats"]))
    canal = int(instrument.integers(2))
    if etat in ("atomique_bruite", "nv_bruite"):
        canal = int(etat == "nv_bruite")
        t = m["t_s"].to_numpy()
        u = (t-t.min()) / max(np.ptp(t), 1e-12)
        bruit = instrument.uniform(*cfg["bruit_add_nT"])
        derive = instrument.uniform(*cfg["derive_nT"])
        # Offset par passage + dérive lente + bruit indépendant de chaque lecture.
        lignes = m["ligne"].to_numpy(dtype=int)
        biais = instrument.normal(0, bruit, int(lignes.max()) + 1)
        vals[:, canal] += biais[lignes] + derive*(u-0.5) + instrument.normal(0, bruit, len(t))
    elif etat == "lacune":
        longueur = max(1, round(len(m)*instrument.uniform(*cfg["fraction_lacune"])))
        debut = int(instrument.integers(len(m)-longueur+1))
        valid[debut:debut+longueur, canal] = False
    elif etat == "perte_capteur":
        valid[:, canal] = False
    image = projeter(m, vals, valid, geo)
    assert np.isfinite(image).all() and image[2:].any()
    mines, debris = objs[objs.mine], objs[~objs.mine]
    def xyz(table):
        return table[["x","y","z"]].to_numpy(dtype=float).tolist()
    etiq = dict(id=f"{part}/{indice}", seed_terrain=seeds[1], parametres=p, graines=r["graines"],
                seed_observation=seeds[7], etat=etat, canal=canal, references_nT=refs, n_fenetres=len(m),
                xyz=xyz(mines), types=mines.type.tolist(), debris=xyz(debris), types_debris=debris.type.tolist())
    assert len(mines) == a+b and len(debris) == c["n_debris"]
    return image, etiq


def lot(args):
    racine, plan, part, premier, vides, geo = args
    dest = racine / part / f"{premier:07d}"
    if dest.is_dir():
        return 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".en-cours-") as tmp:
        stage = Path(tmp)/"lot"
        stage.mkdir()
        images = np.lib.format.open_memmap(stage/"images.npy", mode="w+", dtype="float32",
                  shape=(len(vides),4,geo["hauteur"],geo["largeur"]))
        annotations = []
        for j, vide in enumerate(vides):
            image, scene = un_terrain(plan, part, premier+j, vide, geo)
            images[j] = image
            annotations.append(scene)
        images.flush()
        del images
        (stage/"scenes.json").write_text(json.dumps(annotations, ensure_ascii=False), encoding="utf-8")
        stage.rename(dest)
    return len(vides)


def fabriquer(plan, racine, workers, train_jusqua=None, finales=True):
    if not 0 <= plan["graine"] < 2**32 or type(plan["lot"]) is not int or plan["lot"] < 1 or workers < 1:
        raise ValueError("Vérifier la graine, le nombre de processus et la taille de lot.")
    if set(plan["tailles"]) != set(PARTS) or any(v<1 for v in plan["tailles"].values()):
        raise ValueError("Prévoir au moins une scène par partition.")
    cible_train = plan["tailles"]["train"] if train_jusqua is None else int(train_jusqua)
    if not 1 <= cible_train <= plan["tailles"]["train"]:
        raise ValueError("Le palier demandé doit se situer dans la capacité d'entraînement.")
    sign = signature(plan)
    racine = Path(racine)/sign[:16]
    racine.mkdir(parents=True, exist_ok=True)
    geo = grille(plan["physique"]["zone"], plan["physique"]["pas_m"])
    with FileLock(str(racine/".generation.lock")):
        contrat = dict(signature=sign, plan=plan, grille=geo, canaux=["atomique_nT","nv_nT","masque_atomique","masque_nv"])
        lots = []
        for k, part in enumerate(PARTS):
            n = plan["tailles"][part]
            limite = cible_train if part == "train" else n
            if part not in ("train", "selection") and not finales:
                continue
            vides = np.zeros(n, dtype=bool)
            rng = np.random.default_rng([plan["graine"], k, 719])
            vides[rng.permutation(n)[:int(n*plan["physique"]["fraction_vide"]+0.5)]] = True
            for i in range(0,limite,plan["lot"]):
                if not (racine/part/f"{i:07d}").is_dir():
                    lots.append((racine,plan,part,i,vides[i:i+plan["lot"]].tolist(),geo))
        chemin = racine/"manifeste.json"
        if not lots and chemin.is_file():
            return racine
        t = time.perf_counter()
        compte = 0
        if workers == 1:
            for job in lots:
                compte += lot(job)
        else:
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
                for i, termine in enumerate(pool.map(lot,lots)):
                    compte += termine
                    if i % max(1,len(lots)//10) == 0:
                        print(f"{compte} nouvelles scènes publiées", flush=True)
        dernier = dict(nouvelles_scenes=compte, secondes=time.perf_counter()-t, processus=workers)
        precedent = json.loads(chemin.read_text()) if chemin.exists() else {}
        contrat["premiere_generation"] = precedent.get("premiere_generation", dernier)
        contrat["historique_generation"] = precedent.get("historique_generation", []) + [dernier]
        contrat["derniere_generation"] = dernier
        tmp = chemin.with_suffix(".tmp")
        tmp.write_text(json.dumps(contrat, indent=2), encoding="utf-8")
        tmp.replace(chemin)
    return racine


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--sortie", type=Path, required=True)
    parser.add_argument("--processus", type=int, default=4)
    parser.add_argument("--train-jusqua", type=int, help="Publier les lots couvrant ce préfixe du train")
    parser.add_argument("--developpement", action="store_true", help="Générer uniquement le train demandé et la sélection")
    args = parser.parse_args()
    print(fabriquer(json.loads(args.plan.read_text(encoding="utf-8")), args.sortie, args.processus,
                    args.train_jusqua, not args.developpement), flush=True)
