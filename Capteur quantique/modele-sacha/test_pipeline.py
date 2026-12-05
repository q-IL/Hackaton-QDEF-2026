import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import h5py
import numpy as np
import pandas as pd

from cartes import carte_striee, grille
from donnees import TerrainsMagnetiques
from generer import ICI, creer_manifeste, generer


class TestCartes(unittest.TestCase):
    def test_mesure_nulle_couverture_et_ordre_du_serpentin(self):
        mesures = pd.DataFrame({
            "x_m": [1, 1, 0, 0, 2], "y_m": [1, 0.9, 0, 1, 1],
            "module_atomique_nT": [12, 14, 10, 15, 99], "Bz_nv_nT": [-1, 1, -2, 4, 99],
            "module_vrai_nT": [999] * 5, "Bz_vrai_nT": [999] * 5,
        })
        geo = grille([0, 1, 0, 1], 0.5)
        image = carte_striee(mesures, [10, -2], geo)
        np.testing.assert_array_equal(image[:, 2, 2], [3, 2, 1])
        np.testing.assert_array_equal(image[:, 0, 0], [0, 0, 1])
        np.testing.assert_array_equal(image[:, 0, 1], [0, 0, 0])
        np.testing.assert_array_equal(carte_striee(mesures.iloc[::-1], [10, -2], geo), image)

    def test_reprise_deterministe_et_annotations(self):
        cfg = json.loads((ICI / "configuration.json").read_text())
        cfg.update(fraction_sans_mine=0.5, effectifs_m16=[1], effectifs_grosses=[0],
                   tirages_champ={"n_debris": [1]}, atomique={"bruit_rose_pt": 0})
        cfg["champ"].update(zone=[0, 0.4, 0, 0.3], espacement_debris=0.02, sigma_sol_nT=0)
        manifeste = creer_manifeste(cfg, nombre=6, graine=42, par_lot=2)
        with TemporaryDirectory() as tmp:
            destination = Path(tmp) / "jeu"
            bilan = generer(destination, manifeste, processus=1)
            for stats in bilan.values():
                self.assertEqual(stats["sans_mine"], stats["sans_mine_avec_debris"])
            graines = set()
            for part in manifeste["partitions"]:
                ds = TerrainsMagnetiques(destination, part)
                for i in range(len(ds)):
                    image, cible = ds[i]
                    graines.add(ds.scenario(i)["graines"]["seed"])
                    self.assertEqual(cible["mines_xyz_m"].shape[0], cible["masque_centres"].sum().item())
                    self.assertEqual(cible["debris_xyz_m"].shape, (1, 3))
                    self.assertEqual(image.shape, (3, 7, 9))
            self.assertEqual(len(graines), 6)

            sain = destination / "train" / "0000000.h5"
            date_avant = sain.stat().st_mtime_ns
            perdu = destination / "train" / "0000002.h5"
            copie = perdu.rename(Path(tmp) / "avant.h5")
            # Reprise du lot manquant avec des processus différents.
            generer(destination, manifeste, processus=2)
            self.assertEqual(sain.stat().st_mtime_ns, date_avant)
            with h5py.File(copie) as avant, h5py.File(perdu) as apres:
                for i in avant:
                    for cle in ("image", "objets", "points"):
                        np.testing.assert_array_equal(avant[i][cle][...], apres[i][cle][...])
                    self.assertEqual(avant[i].attrs["scenario"], apres[i].attrs["scenario"])


if __name__ == "__main__":
    unittest.main()
