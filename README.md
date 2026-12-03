# Prédiction du diabète avec PySpark

Projet de classification : prédire si un patient est diabétique à partir de mesures médicales, avec **PySpark** (Spark ML) et une **forêt aléatoire**.

## Objectif

À partir de 8 variables médicales (glycémie, âge, IMC, etc.), prédire la variable `Outcome` :

- `1` : patient diabétique
- `0` : patient non diabétique

## Données

- Source : dépôt [education454/diabetes_dataset](https://github.com/education454/diabetes_dataset), cloné automatiquement par le notebook.
- Fichiers utilisés : `diabetes.csv` (entraînement et test) et `new_test.csv` (nouveaux patients à prédire).
- 2000 patients, 8 variables explicatives, aucune valeur nulle.
- Classes déséquilibrées : 684 diabétiques (34 %) et 1316 non diabétiques (66 %).

| Variable                 | Description                         |
| ------------------------ | ----------------------------------- |
| Pregnancies              | Nombre de grossesses                |
| Glucose                  | Glycémie                           |
| BloodPressure            | Pression artérielle                |
| SkinThickness            | Épaisseur du pli cutané           |
| Insulin                  | Insulinémie                        |
| BMI                      | Indice de masse corporelle          |
| DiabetesPedigreeFunction | Antécédents familiaux de diabète |
| Age                      | Âge                                |
| Outcome                  | Variable cible (0 ou 1)             |

## Contenu du dépôt

```
.
├── Prediction_diabete_final.ipynb   # notebook complet (code, résultats, synthèse, conclusion)
├── requirements.txt                 # dépendances Python
├── .gitignore
└── README.md
```

Le dossier `diabetes_dataset/` (données) et le dossier `model/` (modèle sauvegardé) sont créés par le notebook lors de l'exécution. Ils ne sont pas versionnés.

## Démarche (7 tâches du notebook)

1. **SparkSession** : installation et lancement de Spark en local.
2. **Exploration** : chargement du CSV, schéma, effectifs par classe, statistiques descriptives.
3. **Nettoyage** : recherche des valeurs nulles, détection des valeurs aberrantes par la méthode IQR, remplacement par la moyenne des valeurs normales.
4. **Corrélation et sélection** : corrélation de chaque variable avec `Outcome`, conservation de celles dont la corrélation absolue est d'au moins 0.1, assemblage en vecteur `features`.
5. **Modèle** : séparation 70 % / 30 % (`seed=42`) et entraînement d'un `RandomForestClassifier` de 100 arbres.
6. **Évaluation et sauvegarde** : AUC, accuracy, matrice de confusion, sauvegarde et rechargement du modèle.
7. **Prédiction** : application du modèle rechargé à de nouveaux patients (`new_test.csv`).

## Résultats

Variables retenues : `Pregnancies`, `Glucose`, `BloodPressure`, `BMI`, `DiabetesPedigreeFunction`, `Age`.
`SkinThickness` (0.075) et `Insulin` (0.074) sont écartées car trop peu corrélées à `Outcome`.

Importance des variables dans le modèle : `Glucose` (0.483), `Age` (0.189), `BMI` (0.175), `Pregnancies` (0.061), `DiabetesPedigreeFunction` (0.059), `BloodPressure` (0.034).

Performances sur le jeu de test (554 patients) :

| Mesure                           | Valeur |
| -------------------------------- | ------ |
| AUC                              | 0.879  |
| Accuracy                         | 0.800  |
| Précision (diabétiques)        | 0.708  |
| Rappel (diabétiques)            | 0.681  |
| Spécificité (non diabétiques) | 0.859  |

Matrice de confusion : 317 vrais négatifs, 52 faux positifs, 59 faux négatifs, 126 vrais positifs.

## Limites

- 59 patients diabétiques sur 185 (environ 32 %) ne sont pas détectés par le modèle.
- Les zéros de `SkinThickness` (573) et `Insulin` (956) sont probablement des valeurs manquantes. Ils n'ont pas été traités.
- Le remplacement des valeurs aberrantes par la moyenne réduit la variance des données.
- Un seul découpage train/test, sans validation croisée ni réglage des hyperparamètres.
- Classes déséquilibrées.

Pistes d'amélioration : imputation par la médiane, validation croisée, réglage de `numTrees` et `maxDepth`, comparaison avec d'autres modèles, pondération des classes.

Ce projet est un exercice pédagogique. Le modèle ne remplace pas un diagnostic médical.

## Installation et exécution

### Prérequis

- Python 3.10 à 3.12
- Java 17 ou 21 (PySpark 4 ne fonctionne pas correctement avec les versions plus anciennes ou trop récentes)
- Git (le notebook clone le jeu de données)

Vérifier Java :

```
java -version
```

### Installation

```
git clone <URL-DU-DEPOT>
cd <NOM-DU-DEPOT>
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux / macOS
pip install -r requirements.txt
```

### Lancement

```
jupyter notebook Prediction_diabete_final.ipynb
```

Puis exécuter les cellules dans l'ordre.

### Remarques selon le système

**Windows.** Spark a besoin de `winutils.exe` et `hadoop.dll` pour sauvegarder le modèle (tâche 6). Sans eux, l'erreur `HADOOP_HOME and hadoop.dll are unset` apparaît à la sauvegarde. Il faut :

1. placer ces deux fichiers dans un dossier `bin` (par exemple `C:\hadoop\bin`) ;
2. définir `HADOOP_HOME` avant le démarrage de Spark.

La cellule de création de la SparkSession du notebook contient des chemins propres à la machine de l'auteur (`HADOOP_HOME`, `JAVA_HOME`). Il faut les adapter à votre installation, ou les supprimer si ces variables sont déjà définies chez vous.

La cellule `! dir diabetes_dataset` est spécifique à Windows. Sous Linux ou macOS, utiliser `! ls diabetes_dataset`.

**Linux, macOS, Google Colab.** Aucune configuration Hadoop n'est nécessaire. Sur Colab, exécuter d'abord `!pip install pyspark -q` et supprimer le bloc de variables d'environnement Windows dans la cellule 2.

## Équipe

| Groupe 2                                                     |
| ------------------------------------------------------------ |
| [Biowa Césaire DENON](https://github.com/BiowaD)             |
| [Delphin AHOUANDJINOU](https://github.com/Delphin97)          |
| [Nazirou SEKO BOUKO](https://github.com/sekoboukonazirou-bit) |
| [Roche Louange KPOKPO](https://github.com/louangekpokpo-oss)  |
| [Josué Caleb ANANI](https://github.com/8bitsSandWitch)       |
| [Sydney DOSSOU](https://github.com/Sydney-D0SSOU)             |

Encadrant : [Dr Babatoundé Moctard OLOULADE](https://github.com/BeObm)

Établissement / cours : ***PIGIER BENIN, MIAD2, Projet Big Data***
