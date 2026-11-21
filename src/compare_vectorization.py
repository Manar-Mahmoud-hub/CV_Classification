
import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score, classification_report

# ==========================================
# 1. CHARGEMENT DES DONNEES
# ==========================================

df = pd.read_csv("data/processed/resumes_clean.csv")

X = df["Resume_clean"]
y = df["Category"]

# ==========================================
# 2. SEPARATION TRAIN / TEST
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Nombre de CV d'entraînement :", len(X_train))
print("Nombre de CV de test :", len(X_test))

# ==========================================
# 3. DEFINITION DES REPRESENTATIONS
# ==========================================

word_vectorizer = TfidfVectorizer(
    analyzer="word",
    ngram_range=(1, 2),
    max_features=30000,
    min_df=2,
    sublinear_tf=True
)

char_vectorizer = TfidfVectorizer(
    analyzer="char",
    ngram_range=(3, 5),
    max_features=50000,
    min_df=2,
    sublinear_tf=True
)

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

# ==========================================
# 4. DEFINITION DES MODELES
# ==========================================

experiments = {
    "TF-IDF Word": word_vectorizer,
    "TF-IDF Character": char_vectorizer,
    "TF-IDF Word + Character": combined_vectorizer
}

results = []

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

best_f1 = -1
best_model = None
best_name = None

# ==========================================
# 5. ENTRAINEMENT ET EVALUATION
# ==========================================

for name, vectorizer in experiments.items():

    print("\n" + "=" * 55)
    print("EXPERIENCE :", name)
    print("=" * 55)

    model = Pipeline([
        ("tfidf", vectorizer),
        ("classifier", LinearSVC(
            C=5,
            class_weight="balanced",
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(
        y_test, y_pred, average="macro", zero_division=0
    )
    f1_weighted = f1_score(
        y_test, y_pred, average="weighted", zero_division=0
    )

    print("Accuracy :", round(accuracy, 4))
    print("F1 Macro :", round(f1_macro, 4))
    print("F1 Weighted :", round(f1_weighted, 4))

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "F1_macro": f1_macro,
        "F1_weighted": f1_weighted
    })

    if f1_macro > best_f1:
        best_f1 = f1_macro
        best_model = model
        best_name = name

# ==========================================
# 6. COMPARAISON DES RESULTATS
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1_macro",
    ascending=False
)

print("\n===== COMPARAISON FINALE =====")
print(results_df.to_string(index=False))

results_df.to_csv(
    "reports/vectorization_comparison.csv",
    index=False
)

# ==========================================
# 7. SAUVEGARDE DU MEILLEUR MODELE
# ==========================================

joblib.dump(
    best_model,
    "models/best_vectorization_model.joblib"
)

print("\nMeilleure représentation :", best_name)
print("Meilleur F1 macro :", round(best_f1, 4))
print("Modèle sauvegardé dans models/")
