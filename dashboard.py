from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from comptage import compter_tomates
from segmentation import segmenter_couleur, segmenter_tomates

st.set_page_config(page_title='TomatoVision', page_icon='🍅', layout='wide')

# Style de l'interface
VERT, ROUGE, BLEU = '#245C43', '#D65A4A', '#467C9B'
st.markdown('''<style>
.stApp {background-color: #F5F7F5; color: #24332C;}
[data-testid="stMetric"] {background: white; padding: 16px; border-radius: 10px;
 border: 1px solid #DDE7DF; border-left: 4px solid #245C43;}
[data-testid="stMetric"] * {color: #24332C !important;}
h1, h2, h3 {color: #245C43 !important;}
</style>''', unsafe_allow_html=True)
plt.rcParams.update({'figure.facecolor': 'white', 'axes.facecolor': 'white',
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'font.size': 10, 'axes.grid': True, 'grid.alpha': 0.15})

# Chemins des données
racine = Path(__file__).resolve().parent
dataset = racine / 'dataset'
if not dataset.exists():
    dataset = racine.parent / 'dataset'
dossier = dataset / 'challenge'
chemin_csv = racine / 'resultats_croissance.csv'
if not chemin_csv.exists():
    chemin_csv = dossier / 'resultats_croissance.csv'
if not chemin_csv.exists():
    st.error('Fichier resultats_croissance.csv introuvable.')
    st.stop()
table = pd.read_csv(chemin_csv).sort_values('jour')
photos = sorted((dossier / 'cam_1_rgb12').glob('*.png'))
profondeurs = sorted((dossier / 'cam_1_depth12').glob('*.png'))
images = sorted((dataset / 'images').glob('*.jpg'))
seuil = table[table['rouge_pct'] >= 5]
recolte = seuil.iloc[0] if not seuil.empty else None
jour_recolte = int(recolte['jour']) if recolte is not None else None


def lire_rgb(chemin):
    img = cv2.imread(str(chemin), cv2.IMREAD_REDUCED_COLOR_4)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img is not None else None


def lire_depth(chemin):
    img = cv2.imread(str(chemin), cv2.IMREAD_UNCHANGED)
    return img[::4, ::4].astype(float) if img is not None else None


def courbe(colonne, titre, couleur, jour):
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.plot(table['jour'], table[colonne], color=couleur, linewidth=2.5)
    ax.fill_between(table['jour'].to_numpy(), table[colonne].to_numpy(), color=couleur, alpha=0.12)
    if jour is not None:
        ax.axvline(jour, color='#68776E', linestyle='--', linewidth=1)
    ax.set_title(titre)
    ax.set_xlabel('Jour')
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


st.title('🍅 TomatoVision')
st.subheader('Suivi de la croissance et de la maturité des tomates')
st.caption('Vision par ordinateur · Sujet 19 · Asmaa EL GHAZOUANI et Jihane MAAZAMI')
a, b, c, d = st.columns(4)
a.metric('Récolte estimée', f'Jour {jour_recolte}' if jour_recolte is not None else 'Non atteint')
b.metric('Exactitude maturité', '87,2 %')
c.metric('IoU moyen U-Net', '0,6908')
d.metric('IoU moyen HSV', '0,354')

onglets = st.tabs(['Suivi par jour', 'Segmentation', 'Croissance', 'Maturité', 'Récolte', 'Comptage'])

with onglets[0]:
    jours = table['jour'].astype(int).tolist()
    jour = st.select_slider('Choisir le jour', options=jours,
                            value=jour_recolte if jour_recolte in jours else jours[-1])
    ligne = table.loc[table['jour'] == jour].iloc[0]
    st.subheader(f"Jour {jour} — {ligne['date']}")
    if ligne['rouge_pct'] >= 5:
        st.success('Seuil de récolte atteint (5 % de pixels rouges).')
    else:
        st.info('Seuil de récolte non atteint.')
    a, b, c = st.columns(3)
    a.metric('Surface couverte', f"{ligne['surface_pct']:.1f} %")
    b.metric('Indice de hauteur', f"{ligne['hauteur_mediane']:.0f}")
    c.metric('Pixels rouges', f"{ligne['rouge_pct']:.2f} %")
    if len(photos) == len(profondeurs) == 75:
        img = lire_rgb(photos[jour])
        sol = lire_depth(profondeurs[-1])
        profondeur = lire_depth(profondeurs[jour])
        if img is not None and sol is not None and profondeur is not None and np.any(sol > 0):
            reference = np.median(sol[sol > 0])
            plantes = ((profondeur > 0) & (profondeur < reference - 100)).astype(np.uint8) * 255
            rouge = segmenter_couleur(img, 170, 10, s_min=140, v_min=120).astype(np.uint8) * 255
            a.image(img, caption='Photo RGB')
            b.image(plantes, caption='Plantes (profondeur)')
            c.image(rouge, caption='Pixels rouges')
        else:
            st.info('Images illisibles ou profondeur indisponible.')
    else:
        st.info('Les 75 images RGB et les 75 images de profondeur sont nécessaires pour cet aperçu.')

with onglets[1]:
    st.subheader('Comparaison HSV et U-Net')
    st.write('IoU moyen : plus la valeur est proche de 1, meilleure est la segmentation.')
    scores = pd.DataFrame({'HSV': [0.547, 0.023, 0.354], 'U-Net': [0.8030, 0.4986, 0.6908]},
                          index=['Mobile', 'Drone', 'Toutes'])
    a, b = st.columns([3, 2])
    fig, ax = plt.subplots(figsize=(7, 3.5))
    scores.plot.bar(ax=ax, color=[ROUGE, VERT], rot=0)
    for barres in ax.containers:
        ax.bar_label(barres, fmt='%.3f', fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_ylabel('IoU moyen')
    fig.tight_layout()
    a.pyplot(fig)
    plt.close(fig)
    b.dataframe(scores.style.format({'HSV': '{:.3f}', 'U-Net': '{:.4f}'}))
    st.caption('Résultats enregistrés dans les notebooks. Les conditions de comparaison ne sont pas entièrement identiques. U-Net : images de 448 × 256 pixels.')
    st.subheader('Exemple de segmentation HSV')
    type_image = st.radio('Type d’image', ['Mobile', 'Drone'], horizontal=True)
    # La source de chaque image est indiquée dans les CSV du dataset.
    sources = {}
    for split in ['train', 'val', 'test']:
        chemin = dataset / 'splits' / f'images_{split}.csv'
        if chemin.exists():
            infos = pd.read_csv(chemin)
            if {'filename', 'source'}.issubset(infos.columns):
                for nom, source in zip(infos['filename'], infos['source']):
                    sources[str(nom).replace('\\', '/').split('/')[-1]] = str(source).lower().strip()
    choix = [p for p in images if sources.get(p.name, '').startswith(type_image.lower())]
    if choix:
        nom = st.selectbox('Image à segmenter', choix, format_func=lambda p: p.name)
        img = lire_rgb(nom)
        if img is not None:
            a, b = st.columns(2)
            a.image(img, caption=f'Image originale – {type_image}')
            b.image(segmenter_tomates(img).astype(np.uint8) * 255, caption='Masque HSV')
    else:
        st.info(f'Aucune image {type_image.lower()} trouvée. Vérifiez dataset/images et dataset/splits.')

with onglets[2]:
    st.subheader('Évolution de la croissance')
    a, b = st.columns(2)
    with a:
        courbe('surface_pct', 'Surface couverte (%)', VERT, jour)
    with b:
        courbe('hauteur_mediane', 'Indice de hauteur', BLEU, jour)
    st.info("La surface est saturée après environ 15 jours. L'unité de hauteur n'est pas confirmée.")

with onglets[3]:
    st.subheader('Classification des stades de maturité')
    st.write('1 301 régions évaluées à partir des contours annotés du dataset.')
    matrice = np.array([[795, 58, 1], [23, 126, 56], [0, 28, 214]])
    noms = ['Immature', 'Transition', 'Mûr']
    for colonne, i in zip(st.columns(3), range(3)):
        colonne.metric(noms[i], f'{100 * matrice[i,i] / matrice[i].sum():.1f} %')
    a, b = st.columns(2)
    fig, ax = plt.subplots(figsize=(4.5, 3.8))
    ax.grid(False)
    ax.imshow(matrice, cmap='Greens')
    ax.set_xticks(range(3), noms)
    ax.set_yticks(range(3), noms)
    ax.set_xlabel('Stade prédit')
    ax.set_ylabel('Vrai stade')
    for i in range(3):
        for j in range(3):
            ax.text(j, i, matrice[i,j], ha='center', va='center', color='white' if matrice[i,j] > 400 else '#24332C')
    fig.tight_layout()
    a.pyplot(fig)
    plt.close(fig)
    b.dataframe(pd.DataFrame({'HSV': [87.2], 'Lab': [86.5]}, index=['Exactitude (%)']))
    b.write('Le stade de transition est le plus difficile à distinguer.')

with onglets[4]:
    if recolte is not None:
        st.subheader(f"Récolte estimée : jour {jour_recolte} — {recolte['date']}")
    else:
        st.info('Le seuil de 5 % ne figure pas dans les données disponibles.')
    courbe('rouge_pct', 'Pixels rouges (%)', ROUGE, jour_recolte)
    st.table(pd.DataFrame({'Repère': ['Seuil de 5 % de rouge', 'Extrapolation (cible 10 %)',
                                      '50 % de tomates rouges (récoltes réelles)', 'Fin de l’essai'],
                           'Jour': [str(jour_recolte) if jour_recolte is not None else 'Non atteint', '78,1', '70,5 (interpolation)', '74']}).set_index('Repère'))
    st.caption('Seuil empirique choisi après comparaison avec les données réelles. La date reste une estimation.')

with onglets[5]:
    st.subheader('Comptage automatique — méthode classique')
    if images:
        nom = st.selectbox('Image à compter', images, format_func=lambda p: p.name, key='compte')
        img = cv2.imread(str(nom))
        if img is not None:
            nombre, res = compter_tomates(img)
            st.metric('Tomates détectées', nombre)
            a, b = st.columns(2)
            a.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption='Image originale')
            b.image(res, caption='Tomates détectées')
            st.caption('Estimation par Otsu, watershed et filtrage. Des fruits peuvent être oubliés ou confondus avec le feuillage.')
        else:
            st.warning('Image illisible.')
    else:
        st.info('Images introuvables dans dataset/images.')
