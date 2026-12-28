import cv2
import numpy as np


def charger_rgb(chemin):
    """Lire une image en taille réduite (1/4) et la passer en RGB."""
    img = cv2.imread(chemin, cv2.IMREAD_REDUCED_COLOR_4)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def segmenter_couleur(img_rgb, h_min, h_max, s_min=80, v_min=40):
    """Garder les pixels dont la couleur HSV est dans l'intervalle."""
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    H, S, V = cv2.split(hsv)
    if h_min <= h_max:
        teinte = (H >= h_min) & (H <= h_max)
    else:  # le rouge est aux deux bouts de l'échelle
        teinte = (H >= h_min) | (H <= h_max)
    return teinte & (S > s_min) & (V > v_min)


def segmenter_tomates(img_rgb, taille_noyau=5):
    """Masque des tomates rouges, oranges et jaunes, puis nettoyage."""
    rouge = segmenter_couleur(img_rgb, 170, 10, s_min=140, v_min=120)
    orange = segmenter_couleur(img_rgb, 10, 25, s_min=140, v_min=120)
    jaune = segmenter_couleur(img_rgb, 25, 35, s_min=140, v_min=120)
    masque = (rouge | orange | jaune).astype(np.uint8) * 255

    noyau = np.ones((taille_noyau, taille_noyau), np.uint8)
    masque = cv2.morphologyEx(masque, cv2.MORPH_OPEN, noyau)   # enlever les points isolés
    masque = cv2.morphologyEx(masque, cv2.MORPH_CLOSE, noyau)  # boucher les petits trous
    return masque > 0


def iou(masque, verite):
    """Comparer deux masques : 1 = parfait, 0 = raté."""
    union = (masque | verite).sum()
    if union == 0:
        return 1.0
    return (masque & verite).sum() / union