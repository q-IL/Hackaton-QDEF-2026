"""Chargement à la demande des terrains dans un DataLoader PyTorch."""

import json
from operator import index
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from cartes import pixels_xy


def positions_m(objets):
    xyz = np.column_stack([objets[axe] for axe in ("x", "y", "z")])
    return torch.from_numpy(xyz.astype(np.float32))


class TerrainsMagnetiques(Dataset):
    """Un élément contient (image à trois canaux, annotations du terrain)."""

    def __init__(self, dossier, partition="train"):
        self.dossier = Path(dossier)
        self.partition = partition
        self.manifeste = json.loads((self.dossier / "manifeste.json").read_text(encoding="utf-8"))
        if self.manifeste["format"] != 1 or not self.manifeste.get("complet"):
            raise ValueError("Le chargeur attend un jeu de format 1 entièrement généré.")
        self.taille = self.manifeste["partitions"][partition]
        self.grille = self.manifeste["grille"]

    def __len__(self):
        return self.taille

    def _emplacement(self, numero):
        numero = index(numero)
        if numero < 0:
            numero += self.taille
        if not 0 <= numero < self.taille:
            raise IndexError(numero)
        par_lot = self.manifeste["par_lot"]
        debut = (numero // par_lot) * par_lot
        return self.dossier / self.partition / f"{debut:07d}.h5", str(numero)

    def __getitem__(self, numero):
        chemin, cle = self._emplacement(numero)
        # Le fichier appartient à cette lecture, y compris avec plusieurs workers.
        with h5py.File(chemin, "r") as fichier:
            terrain = fichier[cle]
            image = torch.from_numpy(terrain["image"][...])
            objets = terrain["objets"][...]
        mines, debris = objets[objets["mine"]], objets[~objets["mine"]]
        ix, iy = pixels_xy(mines["x"], mines["y"], self.grille)
        centres = torch.zeros((1, *image.shape[-2:]), dtype=torch.float32)
        centres[0, iy, ix] = 1
        cible = dict(terrain_id=f"{self.partition}/{cle}", mines_xyz_m=positions_m(mines),
                     types_mines=mines["type"].astype(str).tolist(), masque_centres=centres,
                     debris_xyz_m=positions_m(debris), types_debris=debris["type"].astype(str).tolist())
        return image, cible

    def points(self, numero):
        """Fenêtres du drone avant regroupement en pixels, dans l'ordre du vol."""
        if not self.manifeste["configuration"]["conserver_points"]:
            raise ValueError("La configuration de ce jeu a désactivé la conservation des points.")
        chemin, cle = self._emplacement(numero)
        with h5py.File(chemin, "r") as fichier:
            return fichier[cle]["points"][...]

    def scenario(self, numero):
        """Paramètres effectifs et graines utilisés par le simulateur."""
        chemin, cle = self._emplacement(numero)
        with h5py.File(chemin, "r") as fichier:
            return json.loads(fichier[cle].attrs["scenario"])


def assembler_lot(exemples):
    """Empile les images et conserve le nombre propre d'objets de chaque terrain."""
    images, cibles = zip(*exemples)
    return torch.stack(images), list(cibles)
