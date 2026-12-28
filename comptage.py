import cv2
import numpy as np
from skimage.feature import peak_local_max
from skimage.filters import threshold_otsu
from skimage.segmentation import watershed


def compter_tomates(img, min_distance=40):
    """Compter les tomates d'une image BGR.
    Retourne (nombre, res) : res est l'image RGB avec les rectangles rouges."""

    # 1. Même largeur pour toutes les images (les réglages sont en pixels)
    echelle = 1536 / img.shape[1]
    petite = cv2.resize(img, None, fx=echelle, fy=echelle)

    # 2. HSV, Otsu sur S puis Otsu sur V
    H, S, V = cv2.split(cv2.cvtColor(petite, cv2.COLOR_BGR2HSV))
    _, masque1 = cv2.threshold(S, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if not np.any(masque1):
        return 0, cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    k = threshold_otsu(V[masque1 > 0])
    masque2 = ((masque1 > 0) & (V > k)).astype(np.uint8) * 255

    # 3. Ouverture
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    ouvert = cv2.morphologyEx(masque2, cv2.MORPH_OPEN, se)

    # 4. Distance et centres
    dist = cv2.distanceTransform(ouvert, cv2.DIST_L2, 5)
    dist = cv2.GaussianBlur(dist, (0, 0), 3)
    centres = peak_local_max(dist, min_distance=min_distance,
                             labels=(ouvert > 0).astype(int), exclude_border=False)
    marqueurs = np.zeros(ouvert.shape, dtype=np.int32)
    for i, (y, x) in enumerate(centres, start=1):
        marqueurs[y, x] = i

    # 5. Watershed
    zones = watershed(-dist, marqueurs, mask=(ouvert > 0))

    # 6. Filtres et rectangles
    res = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    nombre = 0
    for i in range(1, len(centres) + 1):
        zone = (zones == i).astype(np.uint8)
        if zone.sum() < 1300:                       # trop petite
            continue
        if np.median(S[zone > 0]) < 140:            # trop terne : sol, tige
            continue
        contours, _ = cv2.findContours(zone, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(contours, key=cv2.contourArea)
        solidite = cv2.contourArea(c) / max(cv2.contourArea(cv2.convexHull(c)), 1)
        (_, (l, h), _) = cv2.minAreaRect(c)
        allongement = max(l, h) / max(min(l, h), 1)
        if solidite < 0.75 or allongement > 2.5:    # forme découpée ou allongée
            continue
        x, y, w, h = [int(v / echelle) for v in cv2.boundingRect(c)]
        cv2.rectangle(res, (x, y), (x + w, y + h), (255, 0, 0), max(2, img.shape[1] // 500))
        nombre += 1
    return nombre, res