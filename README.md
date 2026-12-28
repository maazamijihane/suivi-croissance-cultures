# Suivi de la croissance des cultures – Tomates

**Mini-projet de Vision par Ordinateur – Sujet 19**

**Réalisé par :**
- Asmaa EL GHAZOUANI
- Jihane MAAZAMI

**Année universitaire :** 2026-2027

## 1. Présentation du projet

Ce projet porte sur le suivi automatique de la croissance des tomates à partir d'images, en utilisant des techniques de vision par ordinateur classique et de Deep Learning.

L'objectif est d'analyser l'évolution de la culture, d'évaluer la maturité des fruits et d'estimer une période favorable à la récolte. Une extension consacrée au comptage automatique des tomates ainsi qu'un tableau de bord interactif complètent le projet.

## 2. Objectifs

- Segmenter les tomates par des méthodes classiques et par Deep Learning.
- Suivre l'évolution de la surface couverte et de l'indice de hauteur des plantes.
- Identifier trois stades de maturité : immature, transition et mûr.
- Estimer une date de récolte à partir de l'évolution des pixels rouges.
- Comparer les performances de la segmentation HSV et du modèle U-Net.
- Réaliser un comptage automatique des tomates.
- Regrouper les résultats dans un tableau de bord interactif.

## 3. Jeux de données

### AerialYield-T2M

Ce jeu de données contient 677 images de tomates acquises à partir de téléphones mobiles et de drones, accompagnées de masques de segmentation.

Il est utilisé pour la segmentation, l'analyse de la maturité, l'entraînement du modèle U-Net et les essais de comptage.

La répartition des images pour le Deep Learning est la suivante :

| Ensemble | Nombre d'images |
|---|---:|
| Entraînement | 477 |
| Validation | 105 |
| Test | 95 |
| Total | 677 |

### Autonomous Greenhouse Challenge 2024

Ce jeu de données contient des images RGB et des images de profondeur d'une culture de tomates en serre.

La période étudiée comprend 75 jours, du 2 septembre au 15 novembre 2024.

Ces données permettent de suivre la croissance des plantes et d'estimer la date de récolte.

Les jeux de données ne sont pas inclus dans le dépôt en raison de leur volume.

## 4. Méthodes utilisées

### Vision par ordinateur classique

- Segmentation par seuillage dans l'espace colorimétrique HSV.
- Traitements morphologiques.
- Analyse des images de profondeur pour le suivi de la croissance.
- Classification de la maturité dans les espaces HSV et Lab.
- Estimation de la récolte par seuillage et extrapolation.

### Deep Learning

Un modèle U-Net est utilisé pour la segmentation binaire des tomates. Les images sont redimensionnées à 448 × 256 pixels.

Le modèle est entraîné pendant 15 epochs. Le meilleur modèle est sélectionné à partir de l'IoU obtenu sur l'ensemble de validation.

### Comptage automatique

Le comptage repose sur une méthode classique combinant :

- Le seuillage d'Otsu dans l'espace HSV.
- L'ouverture morphologique.
- La transformée de distance et la détection des maxima locaux.
- La segmentation par watershed.
- Le filtrage des régions selon leur aire, leur saturation et leur forme.

Les tomates détectées sont représentées par des rectangles rouges.

## 5. Structure du projet

Les fichiers du projet sont regroupés dans la branche principale `main`.

### Notebooks

| Fichier | Description |
|---|---|
| `partie_classique.ipynb` | Analyse et expérimentation des méthodes classiques |
| `DEEP_LEARNING.ipynb` | Entraînement et évaluation du modèle U-Net |
| `main.ipynb` | Exécution des principales méthodes classiques |
| `main_dl.ipynb` | Utilisation du modèle Deep Learning |
| `comptage.ipynb` | Développement et expérimentation du comptage |
| `test_projet.ipynb` | Vérification des fonctionnalités du projet |

### Modules Python

| Fichier | Description |
|---|---|
| `segmentation.py` | Segmentation par couleur et calcul de l'IoU |
| `croissance.py` | Calcul des indicateurs de croissance |
| `maturite.py` | Classification des stades de maturité |
| `recolte.py` | Estimation de la date de récolte |
| `comptage.py` | Comptage automatique des tomates |
| `donnees_dl.py` | Chargement et préparation des données |
| `outils_dl.py` | Architecture U-Net et fonctions Deep Learning |

### Autres fichiers

| Fichier | Description |
|---|---|
| `dashboard.py` | Tableau de bord interactif |
| `resultats_croissance.csv` | Résultats du suivi temporel |
| `requirements.txt` | Bibliothèques nécessaires |
| `.gitignore` | Exclusion des fichiers locaux non nécessaires |
| `README.md` | Documentation du projet |

## 6. Installation

Cloner le dépôt GitHub :

```bash
git clone https://github.com/maazamijihane/suivi-croissance-cultures.git
cd suivi-croissance-cultures
```

Installer les dépendances :

```bash
python -m pip install -r requirements.txt
```

Les principales bibliothèques utilisées sont OpenCV, NumPy, Pandas, Matplotlib, Scikit-image, Scikit-learn, PyTorch et Streamlit.

## 7. Exécution du projet

### Préparation des données

Télécharger les jeux de données et organiser leurs fichiers selon les répertoires utilisés dans les notebooks :

```text
dataset/
    images/
    masks_overall/
    masks_semantic/
    splits/
    challenge/
        cam_1_rgb12/
        cam_1_depth12/
```

Adapter les chemins d'accès aux données selon l'emplacement du projet sur l'ordinateur.

### Exécution des notebooks

Ouvrir les notebooks avec Jupyter Notebook ou Visual Studio Code.

- `main.ipynb` pour les méthodes classiques.
- `DEEP_LEARNING.ipynb` pour l'entraînement et l'évaluation du modèle.
- `main_dl.ipynb` pour l'utilisation du modèle entraîné.
- `comptage.ipynb` pour les expérimentations de comptage.
- `test_projet.ipynb` pour les vérifications finales.

L'utilisation du modèle entraîné nécessite le fichier de poids `unet_tomates.pt`, obtenu après l'entraînement du U-Net.

### Tableau de bord

Depuis le dossier du projet, exécuter :

```bash
python -m streamlit run dashboard.py
```

Le tableau de bord permet de consulter les résultats de segmentation, de croissance, de maturité, de récolte et de comptage.

## 8. Principaux résultats

### Segmentation

| Méthode | Images mobiles | Images drone |
|---|---:|---:|
| HSV | 0,547 | 0,023 |
| U-Net | 0,8030 | 0,4986 |

Le modèle U-Net obtient un IoU moyen global de 0,6908 sur les 95 images de test.

Le meilleur IoU de validation est de 0,8063, obtenu à l'epoch 10.

La comparaison montre une amélioration avec le Deep Learning. Elle doit toutefois être interprétée avec prudence, les conditions d'évaluation des deux méthodes n'étant pas entièrement identiques.

### Croissance

La surface couverte augmente rapidement durant les premiers jours et atteint une saturation après environ 15 jours. L'indice de hauteur permet de compléter le suivi de la croissance.

### Maturité

La classification HSV atteint une exactitude globale de 87,2 % sur 1 301 régions annotées.

| Stade | Taux de classification correcte |
|---|---:|
| Immature | 93,1 % |
| Transition | 61,5 % |
| Mûr | 88,4 % |

### Récolte

Le seuil de 5 % de pixels rouges est atteint au jour 72, correspondant au 13 novembre 2024.

Cette date constitue une estimation fondée sur un seuil empirique et non une validation agronomique de la date optimale de récolte.

### Comptage

La méthode de comptage est expérimentée sur plusieurs images de tomates. Elle permet de localiser les fruits détectés et d'estimer leur nombre.

L'évaluation du comptage reste qualitative.

## 9. Limites et perspectives

Les principales limites concernent :

- La segmentation des tomates vertes et des petits fruits sur les images de drone.
- La saturation de la surface couverte.
- L'absence de confirmation de l'unité de l'indice de hauteur.
- La difficulté de classification du stade de transition.
- Le caractère empirique du seuil de récolte.
- Les erreurs de comptage liées aux occultations, aux fruits collés et au feuillage.

Les perspectives portent sur l'amélioration de la segmentation, l'utilisation de données supplémentaires, la validation des estimations de récolte et l'évaluation quantitative du comptage.

## 10. Conclusion

Ce projet combine des méthodes classiques de vision par ordinateur et un modèle de Deep Learning pour analyser la croissance et la maturité des tomates.

Le tableau de bord centralise les résultats et facilite leur consultation. Les résultats obtenus montrent l'intérêt de ces techniques pour le suivi automatisé des cultures, tout en mettant en évidence leurs limites dans des conditions d'acquisition complexes.