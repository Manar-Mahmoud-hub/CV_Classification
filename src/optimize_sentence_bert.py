
import pandas as pd
import numpy as np
import joblib
import os

from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score, classification_report

# 1. Charger les données
df = pd.read_csv("data/processed/resumes_clean.csv")

X = df["Resume_clean"].fillna("").astype(str)
y = df["Category"]

# 2. Séparation identique
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 3. Charger Sentence-BERT
encoder = SentenceTransformer("models/sentence_bert_encoder")

# 4. Générer les embeddings
print("Génération des embeddings...")

X_train_emb = encoder.encode(
    X_train.tolist(),
    show_progress_bar=True,
    batch_size=32,
    convert_to_numpy=True
)

X_test_emb = encoder.encode(
    X_test.tolist(),
    show_progress_bar=True,
    batch_size=32,
    convert_to_numpy=True
)

# 5. Optimisation des paramètres SVM
param_grid = {
    "C": [0.01, 0.1, 0.5, 1, 2, 5, 10, 20]
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

grid = GridSearchCV(
    estimator=LinearSVC(
        class_weight="balanced",
        max_iter=5000,
        random_state=42
    ),
    param_grid=param_grid,
    scoring="f1_macro",
    cv=cv,
    n_jobs=-1,
    verbose=2
)

print("\nRecherche des meilleurs paramètres...")
grid.fit(X_train_emb, y_train)

# 6. Évaluation finale
best_model = grid.best_estimator_
y_pred = best_model.predict(X_test_emb)

print("\n===== OPTIMISATION SENTENCE-BERT =====")
print("Meilleurs paramètres :", grid.best_params_)
print("Meilleur F1 Macro CV :", round(grid.best_score_, 4))

print("\nAccuracy :", round(accuracy_score(y_test, y_pred), 4))
print("F1 Macro :", round(f1_score(y_test, y_pred, average="macro"), 4))
print("F1 Weighted :", round(f1_score(y_test, y_pred, average="weighted"), 4))

print("\nRapport de classification :")
print(classification_report(y_test, y_pred, zero_division=0))

# 7. Sauvegarder le meilleur classificateur séparément
os.makedirs("models", exist_ok=True)

joblib.dump(
    best_model,
    "models/optimized_sentence_bert_classifier.joblib"
)

# 8. Sauvegarder les résultats CV
results = pd.DataFrame(grid.cv_results_)
results.to_csv(
    "reports/sentence_bert_grid_search.csv",
    index=False
)

print("\nModèle optimisé sauvegardé.")
