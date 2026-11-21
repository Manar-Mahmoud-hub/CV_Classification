#Nous allons établir un premier modèle de référence avec TF-IDF + Logistic Regression
#Ce premier script :
#- charge les données nettoyées ;
#- sépare les CV en entraînement et test ;
#- transforme les textes avec TF-IDF ;
#- entraîne le modèle ;
#- mesure l'accuracy et le F1-score ;
#- sauvegarde le modèle.

from pathlib import Path

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "resumes_clean.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "resume_classifier.joblib"

# 1. Charger les données
df = pd.read_csv(DATA_PATH)

X = df["Resume_clean"]
y = df["Category"]

# 2. Séparer entraînement et test
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

print("===== DIMENSIONS =====")
print(f"CV d'entraînement : {len(X_train)}")
print(f"CV de test : {len(X_test)}")
print(f"Catégories : {y.nunique()}")

# 3. Créer le pipeline TF-IDF + Logistic Regression
model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            lowercase=False,  # Le texte est déjà en minuscules
            ngram_range=(1, 2),
            max_features=30000,
            min_df=2,
            sublinear_tf=True,
        ),
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42,
        ),
    ),
])

# 4. Entraîner le modèle
print("\n===== ENTRAÎNEMENT =====")
model.fit(X_train, y_train)
print("Entraînement terminé.")

# 5. Évaluer le modèle
y_pred = model.predict(X_test)

print("\n===== RÉSULTATS =====")
print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")

print("\n===== RAPPORT DE CLASSIFICATION =====")
print(classification_report(y_test, y_pred, zero_division=0))

print("\n===== MATRICE DE CONFUSION =====")
print(confusion_matrix(y_test, y_pred))

# 6. Sauvegarder le modèle complet
MODEL_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump(model, MODEL_PATH)

print(f"\nModèle sauvegardé dans : {MODEL_PATH}")
