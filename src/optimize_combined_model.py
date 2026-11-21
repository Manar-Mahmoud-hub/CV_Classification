
import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score, classification_report

# 1. Chargement des données
df = pd.read_csv("data/processed/resumes_clean.csv")

X = df["Resume_clean"]
y = df["Category"]

# 2. Séparation des données
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 3. Combinaison Word + Character
combined_vectorizer = FeatureUnion([
    ("word", TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        max_features=30000,
        min_df=2,
        sublinear_tf=True
    )),
    ("char", TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        max_features=50000,
        min_df=2,
        sublinear_tf=True
    ))
])

# 4. Pipeline
pipeline = Pipeline([
    ("tfidf", combined_vectorizer),
    ("classifier", LinearSVC(
        class_weight="balanced",
        random_state=42
    ))
])

# 5. Paramètres à tester
param_grid = {
    "classifier__C": [1, 2, 5, 10]
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# 6. Grid Search
grid = GridSearchCV(
    pipeline,
    param_grid,
    scoring="f1_macro",
    cv=cv,
    n_jobs=-1,
    verbose=1
)

print("===== OPTIMISATION WORD + CHARACTER =====")

grid.fit(X_train, y_train)

print("\nMeilleurs paramètres :")
print(grid.best_params_)

print("\nMeilleur F1 macro CV :")
print(grid.best_score_)

# 7. Évaluation sur le jeu de test
best_model = grid.best_estimator_

y_pred = best_model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
f1_macro = f1_score(y_test, y_pred, average="macro")
f1_weighted = f1_score(y_test, y_pred, average="weighted")

print("\n===== ÉVALUATION FINALE =====")
print("Accuracy :", round(accuracy, 4))
print("F1 macro :", round(f1_macro, 4))
print("F1 weighted :", round(f1_weighted, 4))

print("\nRapport de classification :")
print(classification_report(y_test, y_pred, zero_division=0))

# 8. Sauvegarde
os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

joblib.dump(
    best_model,
    "models/optimized_combined_classifier.joblib"
)

pd.DataFrame(grid.cv_results_).to_csv(
    "reports/combined_grid_search_results.csv",
    index=False
)

print("\nModèle optimisé sauvegardé avec succès.")
