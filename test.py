import cv2
import matplotlib.pyplot as plt

# 1. Lire l'image (OpenCV la lit en BGR)
img_bgr = cv2.imread("20260416_123109_000009.jpg")

if img_bgr is None:
    print("Erreur : image introuvable. Vérifie le nom et l'emplacement.")
else:
    print("Dimensions (hauteur, largeur, canaux) :", img_bgr.shape)
    print("Type de données :", img_bgr.dtype)

    # 2. Convertir en RGB pour un affichage correct
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    plt.imshow(img_rgb)
    plt.title("Ma première image")
    plt.axis("off")
    plt.show()