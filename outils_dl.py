"""
outils_dl.py : Dataset, modèle U-Net, perte, métrique, entraînement et évaluation.

Convention de formes :
    image  : (3, 256, 448)  float entre 0 et 1   (canaux d'abord, format PyTorch)
    masque : (1, 256, 448)  float, 0 = fond, 1 = tomate
    logits : sortie brute du réseau, un nombre par pixel (sigmoid -> probabilité de tomate)
"""

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# ----------------------------------------------------------------------
# 1. Données : Dataset et DataLoader
# ----------------------------------------------------------------------
class JeuTomates(Dataset):
    """Donne une paire (image, masque) à la fois, au format PyTorch.

    X : tableau (N, 256, 448, 3) en uint8 (0..255)
    Y : tableau (N, 256, 448)    en uint8 (0 ou 1)
    """

    def __init__(self, X, Y):
        self.X = X
        self.Y = Y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        # (H, W, 3) -> (3, H, W), puis 0..255 -> 0..1
        image = torch.from_numpy(self.X[i]).permute(2, 0, 1).float() / 255.0
        # (H, W) -> (1, H, W)
        masque = torch.from_numpy(self.Y[i]).unsqueeze(0).float()
        return image, masque


def creer_loaders(X_train, Y_train, X_val, Y_val, X_test, Y_test, batch=8):
    """Les 3 DataLoader. Seul le train est mélangé."""
    loader_train = DataLoader(JeuTomates(X_train, Y_train), batch_size=batch, shuffle=True)
    loader_val = DataLoader(JeuTomates(X_val, Y_val), batch_size=batch, shuffle=False)
    loader_test = DataLoader(JeuTomates(X_test, Y_test), batch_size=batch, shuffle=False)
    return loader_train, loader_val, loader_test


# ----------------------------------------------------------------------
# 2. Le modèle : petit U-Net
# ----------------------------------------------------------------------
def bloc_conv(c_in, c_out):
    """Brique de base : 2 fois (convolution 3x3 -> BatchNorm -> ReLU).

    La convolution cherche des motifs, BatchNorm stabilise l'apprentissage,
    ReLU garde seulement les valeurs positives. La taille de l'image ne change pas.
    """
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
    )


class PetitUNet(nn.Module):
    """U-Net à 3 niveaux : 16 -> 32 -> 64 filtres, puis 128 au fond (base = 16).

    Idée du U :
      - la descente (encodeur) divise la taille de l'image par 2 à chaque niveau :
        le réseau comprend ce qu'il y a dans l'image ;
      - la montée (décodeur) remultiplie la taille par 2 à chaque niveau :
        le réseau redessine où c'est, pixel par pixel ;
      - les "skip connections" (torch.cat) recopient les détails de la descente
        vers la montée, ce qui garde les contours des petites tomates.
    """

    def __init__(self, base=16):
        super().__init__()
        self.reduire = nn.MaxPool2d(2)  # divise hauteur et largeur par 2

        # Descente
        self.enc1 = bloc_conv(3, base)             # 256 x 448
        self.enc2 = bloc_conv(base, base * 2)      # 128 x 224
        self.enc3 = bloc_conv(base * 2, base * 4)  # 64 x 112

        # Fond du U
        self.fond = bloc_conv(base * 4, base * 8)  # 32 x 56

        # Montée : agrandir (x2), coller le skip, refaire un bloc
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.dec3 = bloc_conv(base * 8, base * 4)   # base*4 (montée) + base*4 (skip)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = bloc_conv(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = bloc_conv(base * 2, base)

        # Sortie : 1 seul canal = un logit par pixel
        self.sortie = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        # Descente (on garde e1, e2, e3 pour les skip connections)
        e1 = self.enc1(x)
        e2 = self.enc2(self.reduire(e1))
        e3 = self.enc3(self.reduire(e2))
        f = self.fond(self.reduire(e3))

        # Montée avec skip connections
        d3 = self.dec3(torch.cat([self.up3(f), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.sortie(d1)


# ----------------------------------------------------------------------
# 3. Perte et métrique
# ----------------------------------------------------------------------
def perte_dice_bce(logits, cible, eps=1.0):
    """Perte = BCE + Dice.

    BCE : erreur pixel par pixel (tomate / pas tomate).
    Dice : mesure le chevauchement prédiction / vrai masque. Utile car les tomates
    ne font que 3 à 10 % des pixels : la BCE seule pousserait à tout prédire "fond".
    """
    bce = F.binary_cross_entropy_with_logits(logits, cible)

    proba = torch.sigmoid(logits)
    inter = (proba * cible).sum(dim=(1, 2, 3))
    somme = proba.sum(dim=(1, 2, 3)) + cible.sum(dim=(1, 2, 3))
    dice = 1 - (2 * inter + eps) / (somme + eps)   # 0 = parfait, 1 = aucun chevauchement
    return bce + dice.mean()


def iou_par_image(logits, cible, seuil=0.5, eps=1e-7):
    """IoU = intersection / union entre masque prédit et vrai masque, une valeur par image."""
    pred = (torch.sigmoid(logits) > seuil).float()
    inter = (pred * cible).sum(dim=(1, 2, 3))
    union = pred.sum(dim=(1, 2, 3)) + cible.sum(dim=(1, 2, 3)) - inter
    return (inter + eps) / (union + eps)


# ----------------------------------------------------------------------
# 4. Entraînement et évaluation
# ----------------------------------------------------------------------
def entrainer_une_epoch(modele, loader, optimiseur):
    """Un passage complet sur le train. Renvoie la perte moyenne."""
    modele.train()
    pertes = []
    for i, (x, y) in enumerate(loader):
        optimiseur.zero_grad()                  # remet les gradients à zéro
        perte = perte_dice_bce(modele(x), y)    # prédire et mesurer l'erreur
        perte.backward()                        # calculer comment corriger
        optimiseur.step()                       # corriger les poids
        pertes.append(perte.item())
        if (i + 1) % 20 == 0:
            print("  batch %d/%d | perte : %.4f" % (i + 1, len(loader), perte.item()))
    return sum(pertes) / len(pertes)


def evaluer(modele, loader):
    """Perte moyenne et IoU moyen sur un loader (val ou test), sans apprendre."""
    modele.eval()
    pertes, ious = [], []
    with torch.no_grad():
        for x, y in loader:
            logits = modele(x)
            pertes.append(perte_dice_bce(logits, y).item())
            ious.append(iou_par_image(logits, y))
    return sum(pertes) / len(pertes), torch.cat(ious).mean().item()


# ----------------------------------------------------------------------
# 5. Prédiction, temps, comptage
# ----------------------------------------------------------------------
def predire(modele, image_uint8):
    """Une image (H, W, 3) uint8 -> masque booléen (H, W)."""
    modele.eval()
    with torch.no_grad():
        x = torch.from_numpy(image_uint8).permute(2, 0, 1).float().unsqueeze(0) / 255.0
        return (torch.sigmoid(modele(x))[0, 0] > 0.5).numpy()


def temps_inference(modele, X, n_chauffe=3):
    """Temps (en ms) du forward pour chaque image de X, après quelques passes de chauffe."""
    modele.eval()
    temps = []
    with torch.no_grad():
        for i in range(n_chauffe):
            x = torch.from_numpy(X[i]).permute(2, 0, 1).float().unsqueeze(0) / 255.0
            modele(x)
        for i in range(len(X)):
            x = torch.from_numpy(X[i]).permute(2, 0, 1).float().unsqueeze(0) / 255.0
            t0 = time.perf_counter()
            modele(x)
            temps.append((time.perf_counter() - t0) * 1000)
    return np.array(temps)


def compter_objets(binaire, aire_min=0):
    """Nombre d'objets (8-connexité) d'aire >= aire_min, et leurs aires (fond exclu)."""
    import cv2   # importé ici pour que le reste du module marche même sans OpenCV

    n, L, stats, cent = cv2.connectedComponentsWithStats(binaire.astype(np.uint8), connectivity=8)
    aires = stats[1:, cv2.CC_STAT_AREA]   # ligne 0 = fond
    aires = aires[aires >= aire_min]
    return len(aires), aires
