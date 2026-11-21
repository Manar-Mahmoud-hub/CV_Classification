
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

# 1. Charger les données
df = pd.read_csv("data/processed/resumes_clean.csv")

X = df["Resume_clean"].fillna("").astype(str)
y = df["Category"]

# 2. Séparation stratifiée
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Nombre de CV d'entraînement :", len(X_train))
print("Nombre de CV de test :", len(X_test))

# 3. Charger le modèle Sentence-BERT
print("\nChargement de Sentence-BERT...")

model = SentenceTransformer("all-MiniLM-L6-v2")

# 4. Transformer les CV en embeddings
print("\nGénération des embeddings d'entraînement...")

X_train_embeddings = model.encode(
    X_train.tolist(),
    show_progress_bar=True,
    batch_size=32,
    convert_to_numpy=True
)

print("\nGénération des embeddings de test...")

X_test_embeddings = model.encode(
    X_test.tolist(),
    show_progress_bar=True,
    batch_size=32,
    convert_to_numpy=True
)

# 5. Entraîner le classificateur
print("\nEntraînement du modèle Linear SVM...")

classifier = LinearSVC(
    C=1,
    class_weight="balanced",
    random_state=42,
    max_iter=5000
)

classifier.fit(X_train_embeddings, y_train)

# 6. Prédictions
y_pred = classifier.predict(X_test_embeddings)

# 7. Évaluation
accuracy = accuracy_score(y_test, y_pred)
f1_macro = f1_score(y_test, y_pred, average="macro")
f1_weighted = f1_score(y_test, y_pred, average="weighted")

print("\n========== RÉSULTATS SENTENCE-BERT ==========")
print(f"Accuracy    : {accuracy:.4f}")
print(f"F1 Macro    : {f1_macro:.4f}")
print(f"F1 Weighted : {f1_weighted:.4f}")

print("\nRapport de classification :")
print(classification_report(y_test, y_pred, zero_division=0))

# 8. Sauvegarder le modèle
os.makedirs("models", exist_ok=True)

joblib.dump(
    classifier,
    "models/sentence_bert_classifier.joblib"
)

# Sauvegarder également le modèle Sentence-BERT
model.save("models/sentence_bert_encoder")

print("\nModèles sauvegardés avec succès.")
