
import pandas as pd
import numpy as np
import joblib
import os

from sentence_transformers import SentenceTransformer

from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# 1. CHARGEMENT DES DONNEES
# ==========================================

print("Chargement du dataset...")

df = pd.read_csv("data/processed/resumes_clean.csv")

X = df["Resume_clean"].fillna("").astype(str)
y = df["Category"]

print(f"Nombre total de CV : {len(df)}")
print(f"Nombre de catégories : {y.nunique()}")

# ==========================================
# 2. DIVISION TRAIN / TEST
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print(f"\nNombre de CV d'entraînement : {len(X_train)}")
print(f"Nombre de CV de test : {len(X_test)}")

# ==========================================
# 3. CHARGEMENT DE SENTENCE-BERT
# ==========================================

print("\nChargement de Sentence-BERT...")

encoder = SentenceTransformer("models/sentence_bert_encoder")

# ==========================================
# 4. GENERATION DES EMBEDDINGS
# ==========================================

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

print("\nDimension des embeddings :", X_train_sbert.shape[1])

# ==========================================
# 5. ENTRAINEMENT DU CLASSIFIEUR
# ==========================================

print("\nEntraînement du Linear SVM...")

classifier = LinearSVC(
    C=1,
    class_weight="balanced",
    max_iter=5000,
    random_state=42
)

classifier.fit(X_train_sbert, y_train)

# ==========================================
# 6. PREDICTION
# ==========================================

print("\nPrédiction sur les données de test...")

y_pred = classifier.predict(X_test_sbert)

# ==========================================
# 7. EVALUATION
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

f1_macro = f1_score(
    y_test,
    y_pred,
    average="macro"
)

f1_weighted = f1_score(
    y_test,
    y_pred,
    average="weighted"
)

print("\n========== RESULTATS SENTENCE-BERT NORMALISE ==========")

print(f"Accuracy    : {accuracy:.4f}")
print(f"F1 Macro    : {f1_macro:.4f}")
print(f"F1 Weighted : {f1_weighted:.4f}")

print("\nRapport de classification :")
print(classification_report(y_test, y_pred, zero_division=0))

# ==========================================
# 8. SAUVEGARDE DES RESULTATS
# ==========================================

os.makedirs("reports", exist_ok=True)

results = pd.DataFrame([{
    "Model": "Sentence-BERT Normalized",
    "Accuracy": accuracy,
    "F1_Macro": f1_macro,
    "F1_Weighted": f1_weighted
}])

results.to_csv(
    "reports/normalized_sbert_metrics.csv",
    index=False
)

# Sauvegarde du classifieur
joblib.dump(
    classifier,
    "models/normalized_sbert_classifier.joblib"
)

print("\nRésultats sauvegardés dans reports/normalized_sbert_metrics.csv")
print("Classifieur sauvegardé dans models/normalized_sbert_classifier.joblib")
print("\nExpérience terminée avec succès !")
