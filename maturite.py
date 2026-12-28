import cv2
import numpy as np

from segmentation import charger_rgb

NOMS = ["Immature", "Transition", "Mur"]

# vrai stade : les 6 classes du dataset regroupees en 3
GROUPE_DE = {1: 0, 2: 1, 3: 1, 4: 1, 5: 2, 6: 2}


def charger_stades(chemin_masque, forme):
    """Lire le masque semantique (stades 1 a 6) a la taille de l'image."""
    sem = cv2.imread(chemin_masque, cv2.IMREAD_GRAYSCALE)
    return cv2.resize(sem, (forme[1], forme[0]), interpolation=cv2.INTER_NEAREST)


def teinte_moyenne(canal_h, masque):
    """Teinte moyenne d'une region (le rouge est ramene pres de 0)."""
    h = canal_h[masque].astype(int)
    h = np.where(h > 90, h - 180, h)
    return h.mean()


def predire_stade(h_moyen):
    """0 = immature, 1 = transition, 2 = mur."""
    if h_moyen > 30:
        return 0
    elif h_moyen > 20.5:
        return 1
    return 2


def classer_fruits(img_rgb, sem, aire_min=300):
    """Trouver chaque region du masque et donner son stade predit."""
    H = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)[:, :, 0]
    fruits = []
    for k in range(1, 7):
        binaire = (sem == k).astype(np.uint8)
        n, etiquettes, stats, centres = cv2.connectedComponentsWithStats(binaire)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] >= aire_min:
                stade = predire_stade(teinte_moyenne(H, etiquettes == i))
                fruits.append((stade, centres[i]))
    return fruits


def evaluer(chemins_images, chemins_stades):
    """Matrice de confusion : lignes = vrai stade, colonnes = stade predit."""
    matrice = np.zeros((3, 3), dtype=int)
    for chemin_img, chemin_sem in zip(chemins_images, chemins_stades):
        img = charger_rgb(chemin_img)
        sem = charger_stades(chemin_sem, img.shape[:2])
        H = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)[:, :, 0]

        for k in range(1, 7):
            binaire = (sem == k).astype(np.uint8)
            n, etiquettes, stats, _ = cv2.connectedComponentsWithStats(binaire)
            for i in range(1, n):
                if stats[i, cv2.CC_STAT_AREA] >= 300:
                    pred = predire_stade(teinte_moyenne(H, etiquettes == i))
                    matrice[GROUPE_DE[k], pred] += 1
    return matrice