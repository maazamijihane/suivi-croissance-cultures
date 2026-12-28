import glob
import os

import cv2
import numpy as np


def lire_profondeur(chemin):
    """Lire une image depth en gardant un pixel sur quatre."""
    return cv2.imread(chemin, cv2.IMREAD_UNCHANGED)[::4, ::4].astype(float)


def surface_couverte(d, reference_sol, marge=100):
    """% de l'image plus proche de la camera que le sol (= plante)."""
    masque = (d > 0) & (d < reference_sol - marge)
    return 100 * masque.mean()


def calculer_croissance(dossier_depth):
    """Surface et indice de hauteur du jour 1 au jour 73.

    Les fichiers sont tries par date : une image par jour, sans jour manquant.
    La derniere image (jour 74, sol sans plantes) sert de reference.
    """
    liste = sorted(glob.glob(os.path.join(dossier_depth, "*.png")))

    sol = lire_profondeur(liste[-1])
    reference_sol = np.median(sol[sol > 0])

    jours, surface, hauteur_med, hauteur_p10 = [], [], [], []
    for jour in range(1, len(liste) - 1):
        d = lire_profondeur(liste[jour])
        valides = d[d > 0]  # 0 = pas de mesure
        jours.append(jour)
        surface.append(surface_couverte(d, reference_sol))
        hauteur_med.append(reference_sol - np.median(valides))
        hauteur_p10.append(reference_sol - np.percentile(valides, 10))

    return jours, surface, hauteur_med, hauteur_p10