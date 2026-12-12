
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
# 1. PATHS AND CONFIGURATION
# ==================================================

DATA_PATH = "data/processed/resumes_clean.csv"
ENCODER_PATH = "models/sentence_bert_encoder"

MODEL_PATH = "models/hybrid_classifier_C2.joblib"
METRICS_PATH = "reports/hybrid_metrics_C2.csv"

# Model hyperparameters
TFIDF_WEIGHT = 1.0
SBERT_WEIGHT = 1.0
SVM_C = 2


# ==================================================
# 2. LOAD DATA
# ==================================================

print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH)

X = df["Resume_clean"].fillna("").astype(str)
y = df["Category"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Test samples:", len(X_test))


# ==================================================
# 3. TF-IDF WORD + CHARACTER REPRESENTATION
# ==================================================

print("\nBuilding TF-IDF features...")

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

print("\nFitting TF-IDF on training data...")

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

X_train_tfidf = normalize(X_train_tfidf, norm="l2")
X_test_tfidf = normalize(X_test_tfidf, norm="l2")

print("TF-IDF dimension:", X_train_tfidf.shape[1])


# ==================================================
# 4. SENTENCE-BERT REPRESENTATION
# ==================================================

print("\nLoading Sentence-BERT...")

encoder = SentenceTransformer(ENCODER_PATH)

print("\nEncoding training resumes...")

X_train_sbert = encoder.encode(
    X_train.tolist(),
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True
)

print("\nEncoding test resumes...")

X_test_sbert = encoder.encode(
    X_test.tolist(),
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True
)

print("Sentence-BERT dimension:", X_train_sbert.shape[1])


# ==================================================
# 5. HYBRID FEATURE FUSION
# ==================================================

print("\nCombining TF-IDF and Sentence-BERT features...")

X_train_sbert = csr_matrix(X_train_sbert)
X_test_sbert = csr_matrix(X_test_sbert)

X_train_hybrid = hstack([
    X_train_tfidf * TFIDF_WEIGHT,
    X_train_sbert * SBERT_WEIGHT
], format="csr")

X_test_hybrid = hstack([
    X_test_tfidf * TFIDF_WEIGHT,
    X_test_sbert * SBERT_WEIGHT
], format="csr")

print("Final feature dimension:", X_train_hybrid.shape[1])


# ==================================================
# 6. TRAIN LINEAR SVM
# ==================================================

print(f"\nTraining LinearSVC with C={SVM_C}...")

classifier = LinearSVC(
    C=SVM_C,
    class_weight="balanced",
    max_iter=5000,
    random_state=42
)

classifier.fit(X_train_hybrid, y_train)

print("Training completed.")


# ==================================================
# 7. MODEL EVALUATION
# ==================================================

print("\nEvaluating model...")

y_pred = classifier.predict(X_test_hybrid)

accuracy = accuracy_score(y_test, y_pred)

f1_macro = f1_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

f1_weighted = f1_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

print("\n========== HYBRID MODEL C=2 RESULTS ==========")

print(f"Accuracy    : {accuracy:.4f}")
print(f"Macro F1    : {f1_macro:.4f}")
print(f"Weighted F1 : {f1_weighted:.4f}")

print("\nClassification report:")

print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))


# ==================================================
# 8. SAVE MODEL AND METRICS
# ==================================================

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

joblib.dump(
    {
        "tfidf": tfidf,
        "classifier": classifier,
        "tfidf_weight": TFIDF_WEIGHT,
        "sbert_weight": SBERT_WEIGHT,
        "svm_C": SVM_C
    },
    MODEL_PATH
)

metrics = pd.DataFrame([{
    "Accuracy": accuracy,
    "F1_Macro": f1_macro,
    "F1_Weighted": f1_weighted,
    "TFIDF_Weight": TFIDF_WEIGHT,
    "SBERT_Weight": SBERT_WEIGHT,
    "SVM_C": SVM_C
}])

metrics.to_csv(METRICS_PATH, index=False)

print("\nModel saved successfully:", MODEL_PATH)
print("Metrics saved successfully:", METRICS_PATH)
