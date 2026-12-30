"""
donnees_dl.py : chargement des données du dataset (images, masques overall, splits).

Les chemins des images et des masques sont reconstruits à partir du nom de fichier.
Les images sont réduites à 448 x 256 et gardées en uint8 (0..255). Les masques valent 0 ou 1.
Un fichier cache évite de relire les 677 grandes images (environ 3 min 30 la première fois).
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

TAILLE = (448, 256)   # (largeur, hauteur)


def dossier_dataset():
    """Dossier 'dataset' situé à côté du dossier du notebook (chemin relatif)."""
    return Path.cwd().parent / "dataset"


def lire_split(nom):
    """Lit images_train.csv, images_val.csv ou images_test.csv ('train', 'val', 'test')."""
    return pd.read_csv(dossier_dataset() / "splits" / ("images_%s.csv" % nom))


def chemin_masque(nom_image):
    """Le masque a le même nom que l'image, mais en .png."""
    return dossier_dataset() / "masks_overall" / (Path(nom_image).stem + ".png")


def charger_paire(nom_image, taille=TAILLE):
    """Lit une image et son masque, les réduit, renvoie image (0..1) et masque (0 ou 1)."""
    image = cv2.imread(str(dossier_dataset() / "images" / nom_image))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    masque = cv2.imread(str(chemin_masque(nom_image)), cv2.IMREAD_UNCHANGED)

    image = cv2.resize(image, taille, interpolation=cv2.INTER_AREA)
    masque = cv2.resize(masque, taille, interpolation=cv2.INTER_AREA)

    image = image.astype(np.float32) / 255.0
    masque = (masque > 127).astype(np.float32)
    return image, masque


def charger_jeu(tableau):
    """Toutes les images d'un tableau CSV -> (X uint8 (N,256,448,3), Y uint8 (N,256,448))."""
    images, masques = [], []
    for nom in tableau["filename"]:
        img, msk = charger_paire(nom)
        images.append((img * 255).astype(np.uint8))
        masques.append(msk.astype(np.uint8))
    return np.stack(images), np.stack(masques)


def charger_tout(fichier_cache="cache_256x448.npz"):
    """Renvoie un dictionnaire : X_train, Y_train, X_val, Y_val, X_test, Y_test, df_test, sources.

    Si le cache existe, on le lit (quelques secondes). Sinon on lit les images et on le crée.
    df_test et sources suivent le même ordre que X_test (même CSV, même ordre).
    """
    df_test = lire_split("test")

    if Path(fichier_cache).exists():
        d = np.load(fichier_cache)
        donnees = {cle: d[cle] for cle in ["X_train", "Y_train", "X_val", "Y_val", "X_test", "Y_test"]}
    else:
        X_train, Y_train = charger_jeu(lire_split("train"))
        X_val, Y_val = charger_jeu(lire_split("val"))
        X_test, Y_test = charger_jeu(df_test)
        donnees = dict(X_train=X_train, Y_train=Y_train, X_val=X_val, Y_val=Y_val,
                       X_test=X_test, Y_test=Y_test)
        np.savez(fichier_cache, **donnees)

    donnees["df_test"] = df_test
    donnees["sources"] = df_test["source"].values
    return donnees
