
import pandas as pd
import numpy as np
import joblib
import os

from sentence_transformers import SentenceTransformer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

from scipy.sparse import csr_matrix, hstack


# ==================================================
# 1. CHARGEMENT DES DONNEES
# ==================================================

df = pd.read_csv("data/processed/resumes_clean.csv")

X = df["Resume_clean"].fillna("").astype(str)
y = df["Category"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Nombre de CV d'entraînement :", len(X_train))
print("Nombre de CV de test :", len(X_test))


# ==================================================
# 2. REPRESENTATION TF-IDF WORD + CHARACTER
# ==================================================

print("\nConstruction des vecteurs TF-IDF...")

tfidf = FeatureUnion([
    (
        "word",
        TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            max_features=30000,
            min_df=2,
            sublinear_tf=True
        )
    ),
    (
        "char",
        TfidfVectorizer(
            analyzer="char",
            ngram_range=(3, 5),
            max_features=50000,
            min_df=2,
            sublinear_tf=True
        )
    )
])

# Apprendre le vocabulaire uniquement sur les données d'entraînement
X_train_tfidf = tfidf.fit_transform(X_train)

# Transformer les données de test avec le même vocabulaire
X_test_tfidf = tfidf.transform(X_test)

# Normaliser la représentation lexicale
X_train_tfidf = normalize(X_train_tfidf, norm="l2")
X_test_tfidf = normalize(X_test_tfidf, norm="l2")

print("Dimension TF-IDF :", X_train_tfidf.shape[1])


# ==================================================
# 3. REPRESENTATION SENTENCE-BERT
# ==================================================

print("\nChargement de Sentence-BERT...")

encoder = SentenceTransformer("models/sentence_bert_encoder")

print("\nGénération des embeddings d'entraînement...")

X_train_sbert = encoder.encode(
    X_train.tolist(),
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True
)

print("\nGénération des embeddings de test...")

X_test_sbert = encoder.encode(
    X_test.tolist(),
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True
)

print("Dimension Sentence-BERT :", X_train_sbert.shape[1])


# ==================================================
# 4. FUSION DES DEUX REPRESENTATIONS
# ==================================================

print("\nFusion des représentations...")

# Conversion des embeddings denses en matrices creuses
X_train_sbert = csr_matrix(X_train_sbert)
X_test_sbert = csr_matrix(X_test_sbert)

# Poids identiques pour la première expérience
tfidf_weight = 1.0
sbert_weight = 1.0

X_train_hybrid = hstack([
    X_train_tfidf * tfidf_weight,
    X_train_sbert * sbert_weight
], format="csr")

X_test_hybrid = hstack([
    X_test_tfidf * tfidf_weight,
    X_test_sbert * sbert_weight
], format="csr")

print("Dimension finale :", X_train_hybrid.shape[1])


# ==================================================
# 5. ENTRAINEMENT DU CLASSIFICATEUR
# ==================================================

print("\nEntraînement du Linear SVM...")

classifier = LinearSVC(
    C=1,
    class_weight="balanced",
    max_iter=5000,
    random_state=42
)

classifier.fit(X_train_hybrid, y_train)


# ==================================================
# 6. EVALUATION
# ==================================================

y_pred = classifier.predict(X_test_hybrid)

accuracy = accuracy_score(y_test, y_pred)
f1_macro = f1_score(y_test, y_pred, average="macro")
f1_weighted = f1_score(y_test, y_pred, average="weighted")

print("\n========== RESULTATS MODELE HYBRIDE ==========")

print(f"Accuracy    : {accuracy:.4f}")
print(f"F1 Macro    : {f1_macro:.4f}")
print(f"F1 Weighted : {f1_weighted:.4f}")

print("\nRapport de classification :")

print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))


# ==================================================
# 7. SAUVEGARDE DU MODELE
# ==================================================

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

joblib.dump(
    {
        "tfidf": tfidf,
        "classifier": classifier,
        "tfidf_weight": tfidf_weight,
        "sbert_weight": sbert_weight
    },
    "models/hybrid_classifier.joblib"
)

# Sauvegarder les métriques
metrics = pd.DataFrame([{
    "Accuracy": accuracy,
    "F1_Macro": f1_macro,
    "F1_Weighted": f1_weighted,
    "TFIDF_Weight": tfidf_weight,
    "SBERT_Weight": sbert_weight,
    "SVM_C": 1
}])

metrics.to_csv(
    "reports/hybrid_metrics.csv",
    index=False
)

print("\nModèle hybride sauvegardé avec succès.")
