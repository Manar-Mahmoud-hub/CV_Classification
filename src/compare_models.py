
from pathlib import Path

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed" / "resumes_clean.csv"
MODEL_DIR = BASE_DIR / "models"

# Charger les données
df = pd.read_csv(DATA_PATH)

X = df["Resume_clean"]
y = df["Category"]

# Même séparation pour les deux modèles
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Définir les modèles
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ),

    "Linear SVM": LinearSVC(
        class_weight="balanced",
        random_state=42
    )
}

results = []
trained_models = {}

for name, classifier in models.items():

    print(f"\n===== {name} =====")

    pipeline = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=False,
                ngram_range=(1, 2),
                max_features=30000,
                min_df=2,
                sublinear_tf=True
            )
        ),
        ("classifier", classifier)
    ])

    # Entraînement
    pipeline.fit(X_train, y_train)

    # Prédiction
    y_pred = pipeline.predict(X_test)

    # Évaluation
    accuracy = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(
        y_test, y_pred, average="macro"
    )
    f1_weighted = f1_score(
        y_test, y_pred, average="weighted"
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "F1_macro": f1_macro,
        "F1_weighted": f1_weighted
    })

    trained_models[name] = pipeline

    print(f"Accuracy : {accuracy:.4f}")
    print(f"F1 macro : {f1_macro:.4f}")
    print(f"F1 weighted : {f1_weighted:.4f}")

    print("\nRapport de classification :")
    print(classification_report(
        y_test, y_pred, zero_division=0
    ))

# Comparaison finale
results_df = pd.DataFrame(results)

print("\n===== COMPARAISON DES MODÈLES =====")
print(results_df.to_string(index=False))

# Sauvegarder les résultats
MODEL_DIR.mkdir(parents=True, exist_ok=True)

results_df.to_csv(
    MODEL_DIR / "comparison_results.csv",
    index=False
)

# Sauvegarder le meilleur modèle selon le F1 macro
best_model_name = results_df.loc[
    results_df["F1_macro"].idxmax(), "Model"
]

best_model = trained_models[best_model_name]

joblib.dump(
    best_model,
    MODEL_DIR / "best_resume_classifier.joblib"
)

print(f"\nMeilleur modèle : {best_model_name}")
print("Modèle sauvegardé dans models/best_resume_classifier.joblib")
