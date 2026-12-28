import glob
import os

import numpy as np

from segmentation import charger_rgb, segmenter_couleur


def calculer_rouge(dossier_rgb):
    """% de pixels rouges de chaque jour, du jour 0 au jour 73.

    Une image par jour, triee par date : la position dans la liste = le jour.
    La derniere image (jour 74, plus de plantes) n'est pas utilisee.
    """
    liste = sorted(glob.glob(os.path.join(dossier_rgb, "*.png")))
    rouge = []
    for chemin in liste[:-1]:
        img = charger_rgb(chemin)
        masque = segmenter_couleur(img, 170, 10, s_min=140, v_min=120)
        rouge.append(100 * masque.mean())
    return rouge


def jour_par_seuil(rouge, seuil):
    """Premier jour ou le rouge atteint le seuil (None si jamais atteint)."""
    for jour, valeur in enumerate(rouge):
        if valeur >= seuil:
            return jour
    return None


def jour_par_droite(rouge, debut=65, cible=10):
    """Tracer une droite sur les derniers jours et chercher ou elle atteint la cible."""
    jours = np.arange(debut, len(rouge))
    pente, ordonnee = np.polyfit(jours, rouge[debut:], 1)
    return (cible - ordonnee) / pente


def jour_reel_50():
    """Jour ou 50 % des tomates sont rouges, d'apres les recoltes (compartiment 3.06).

    Mesures reelles : 14.6 % au jour 64 et 68.8 % au jour 74.
    Entre les deux, on suppose une ligne droite.
    """
    return 64 + (50 - 14.6) / (68.8 - 14.6) * (74 - 64)