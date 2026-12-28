import glob
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from comptage import compter_tomates
from segmentation import segmenter_couleur, segmenter_tomates

st.set_page_config(page_title="Suivi des tomates", page_icon="🍅", layout="wide")

# Thème sombre (directement dans ce fichier)
if st.get_option("theme.base") != "dark":
    theme = {"base": "dark", "primaryColor": "#ff6a55", "backgroundColor": "#10201a",
             "secondaryBackgroundColor": "#1a3027", "textColor": "#eef5ee"}
    for option, valeur in theme.items():
        st._config.set_option("theme." + option, valeur)
    st.rerun()

ROUGE, VERT, JAUNE, FOND = "#ff6a55", "#7bd88f", "#f4c95d", "#1a3027"
plt.rcParams.update({"figure.facecolor": FOND, "axes.facecolor": FOND, "text.color": "#eef5ee",
                     "axes.labelcolor": "#eef5ee", "xtick.color": "#eef5ee", "ytick.color": "#eef5ee",
                     "axes.edgecolor": "#4d6b5c", "axes.spines.top": False, "axes.spines.right": False})
st.markdown(f"""<style>
[data-testid="stMetric"] {{background:{FOND}; padding:14px 18px; border-radius:12px;
                          border-left:4px solid {ROUGE};}}
button[data-baseweb="tab"] p {{font-size:1.05rem;}}
</style>""", unsafe_allow_html=True)

DOSSIER = "dataset/challenge"
chemin_csv = DOSSIER + "/resultats_croissance.csv"
if not os.path.exists(chemin_csv):
    chemin_csv = "resultats_croissance.csv"
table = pd.read_csv(chemin_csv)
photos = sorted(glob.glob(DOSSIER + "/cam_1_rgb12/*.png"))
profondeurs = sorted(glob.glob(DOSSIER + "/cam_1_depth12/*.png"))
recolte = table[table["rouge_pct"] >= 5].iloc[0]


def lire_rgb(chemin):
    return cv2.cvtColor(cv2.imread(chemin, cv2.IMREAD_REDUCED_COLOR_4), cv2.COLOR_BGR2RGB)


def lire_depth(chemin):
    return cv2.imread(chemin, cv2.IMREAD_UNCHANGED)[::4, ::4].astype(float)


def courbe(colonne, titre, couleur, jour):
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.plot(table["jour"], table[colonne], color=couleur, linewidth=2.5)
    ax.fill_between(table["jour"], table[colonne], color=couleur, alpha=0.15)
    ax.axvline(jour, color="white", linestyle="--", linewidth=1)
    ax.set_title(titre)
    ax.set_xlabel("Jour")
    st.pyplot(fig)
    plt.close(fig)


st.title("🍅 Suivi de la croissance des tomates")
st.caption("Vision par ordinateur, sujet 19, FST Mohammedia. Asmaa El Ghazouani et Jihane Maazami.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Récolte estimée", f"Jour {int(recolte['jour'])}")
c2.metric("Maturité bien classée", "87,2 %")
c3.metric("IoU U-Net", "0,691")
c4.metric("IoU couleur (HSV)", "0,329")

onglets = st.tabs(["Suivi par jour", "Segmentation", "Croissance", "Maturité", "Récolte", "Comptage"])
images = sorted(glob.glob("dataset/images/*.jpg"))

with onglets[0]:
    jour = st.slider("Choisir le jour", 1, len(table), int(recolte["jour"]))
    ligne = table.iloc[jour - 1]
    st.subheader(f"Jour {jour} : {ligne['date']}")
    if ligne["rouge_pct"] >= 5:
        st.success("Seuil de récolte atteint (5 % de pixels rouges).")
    else:
        st.warning("Seuil de récolte pas encore atteint.")
    a, b, c = st.columns(3)
    a.metric("Surface couverte", f"{ligne['surface_pct']:.1f} %")
    b.metric("Indice de hauteur", f"{ligne['hauteur_mediane']:.0f}")
    c.metric("Pixels rouges", f"{ligne['rouge_pct']:.2f} %")
    if jour < len(photos) and jour < len(profondeurs):
        img = lire_rgb(photos[jour])
        sol = lire_depth(profondeurs[-1])
        reference = np.median(sol[sol > 0])
        d = lire_depth(profondeurs[jour])
        plantes = ((d > 0) & (d < reference - 100)).astype(np.uint8) * 255
        rouge = segmenter_couleur(img, 170, 10, s_min=140, v_min=120).astype(np.uint8) * 255
        a.image(img, caption="Photo")
        b.image(plantes, caption="Plantes (profondeur)")
        c.image(rouge, caption="Pixels rouges")
    else:
        st.info("Images du challenge introuvables dans dataset/challenge.")

with onglets[1]:
    st.subheader("Couleur (HSV) contre U-Net")
    st.write("IoU sur les images de test (448×256). Plus l'IoU est proche de 1, meilleur est le masque.")
    scores = pd.DataFrame({"Couleur (HSV)": [0.487, 0.060, 0.329], "U-Net": [0.803, 0.499, 0.691]},
                          index=["De près", "Drone", "Toutes"])
    gauche, droite = st.columns([3, 2])
    fig, ax = plt.subplots(figsize=(7, 3.5))
    scores.plot.bar(ax=ax, color=[JAUNE, ROUGE], rot=0)
    for barres in ax.containers:
        ax.bar_label(barres, fmt="%.3f", color="#eef5ee")
    ax.set_ylim(0, 1)
    gauche.pyplot(fig)
    plt.close(fig)
    droite.dataframe(scores, width="stretch")
    if images:
        nom = st.selectbox("Image à segmenter par la couleur", images[:50], format_func=os.path.basename)
        img = lire_rgb(nom)
        a, b = st.columns(2)
        a.image(img, caption="Image")
        b.image(segmenter_tomates(img).astype(np.uint8) * 255, caption="Masque HSV")

with onglets[2]:
    st.subheader("Indicateurs de croissance")
    a, b = st.columns(2)
    with a:
        courbe("surface_pct", "Surface couverte (%)", VERT, jour)
    with b:
        courbe("hauteur_mediane", "Indice de hauteur", "#6cc6ff", jour)
    st.info("La surface est saturée après environ 15 jours. L'unité de la hauteur n'est pas confirmée.")

with onglets[3]:
    st.subheader("Trois stades : immature, transition, mûr")
    st.write("1301 régions de test, avec les contours fournis par le dataset.")
    matrice = np.array([[795, 58, 1], [23, 126, 56], [0, 28, 214]])
    noms = ["Immature", "Transition", "Mûr"]
    a, b, c = st.columns(3)
    for colonne, i in zip([a, b, c], range(3)):
        colonne.metric(noms[i], f"{100 * matrice[i, i] / matrice[i].sum():.1f} %",
                       help="Part des régions de ce stade bien classées")
    a, b = st.columns([2, 3])
    fig, ax = plt.subplots(figsize=(4.5, 3.8))
    ax.imshow(matrice, cmap="YlOrRd")
    ax.set_xticks(range(3), noms)
    ax.set_yticks(range(3), noms)
    ax.set_xlabel("Stade prédit")
    ax.set_ylabel("Vrai stade")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, matrice[i, j], ha="center", va="center",
                    color="white" if matrice[i, j] > 400 else "black")
    a.pyplot(fig)
    plt.close(fig)

with onglets[4]:
    st.subheader(f"Récolte estimée : jour {int(recolte['jour'])}, le {recolte['date']}")
    courbe("rouge_pct", "Pixels rouges (%)", ROUGE, int(recolte["jour"]))
    st.table(pd.DataFrame({"Repère": ["Seuil de 5 % de rouge", "Droite (cible 10 %)",
                                      "50 % de tomates rouges (récoltes réelles)", "Fin de l'essai"],
                           "Jour": ["72", "78,1", "70,5 (interpolation)", "74"]}).set_index("Repère"))
    st.caption("Le seuil a été choisi après comparaison avec les données réelles.")

with onglets[5]:
    st.subheader("Comptage des tomates (méthode classique)")
    if images:
        nom = st.selectbox("Image à compter", images[:50], format_func=os.path.basename, key="compte")
        img = cv2.imread(nom)
        img = cv2.resize(img, None, fx=1536 / img.shape[1], fy=1536 / img.shape[1])
        nombre, res = compter_tomates(img)
        st.metric("Tomates détectées", nombre)
        st.image(res)
        st.caption("Résultat approximatif : des tomates cachées peuvent être oubliées.")
    else:
        st.info("Images introuvables dans dataset/images.")