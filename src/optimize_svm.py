
from pathlib import Path

import joblib
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "resumes_clean.csv"
MODEL_DIR = BASE_DIR / "models"

# 1. Charger les données
df = pd.read_csv(DATA_PATH)

X = df["Resume_clean"]
y = df["Category"]

# 2. Séparer train et test
# Le test reste isolé pendant toute l'optimisation.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 3. Construire le pipeline
pipeline = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            lowercase=False,
            max_features=30000,
            min_df=2,
            sublinear_tf=True
        )
    ),
    (
        "classifier",
        LinearSVC(
            class_weight="balanced",
            random_state=42
        )
    )
])

# 4. Définir les hyperparamètres
param_grid = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "classifier__C": [0.1, 0.5, 1, 2, 5, 10]
}

# 5. Validation croisée stratifiée
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring="f1_macro",
    cv=cv,
    n_jobs=-1,
    verbose=1
)

# 6. Optimisation sur les données d'entraînement uniquement
print("===== OPTIMISATION LINEAR SVM =====")

grid_search.fit(X_train, y_train)

print("\nMeilleurs paramètres :")
print(grid_search.best_params_)

print("\nMeilleur F1 macro en validation croisée :")
print(grid_search.best_score_)

# 7. Évaluation finale sur le test indépendant
best_model = grid_search.best_estimator_

y_pred = best_model.predict(X_test)

print("\n===== ÉVALUATION FINALE =====")

print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")

print(
    f"F1 macro : "
    f"{f1_score(y_test, y_pred, average='macro'):.4f}"
)

print(
    f"F1 weighted : "
    f"{f1_score(y_test, y_pred, average='weighted'):.4f}"
)

print("\nRapport de classification :")
print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))

# 8. Sauvegarder le meilleur modèle
MODEL_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump(
    best_model,
    MODEL_DIR / "optimized_resume_classifier.joblib"
)

# Sauvegarder les résultats de la recherche
cv_results = pd.DataFrame(grid_search.cv_results_)

cv_results.to_csv(
    MODEL_DIR / "svm_grid_search_results.csv",
    index=False
)

print("\nModèle optimisé sauvegardé avec succès.")
