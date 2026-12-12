
from pathlib import Path

import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score, classification_report

from scipy.sparse import csr_matrix, hstack


# ==========================================
# 1. PATHS AND CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "resumes_clean.csv"
ENCODER_PATH = BASE_DIR / "models" / "sentence_bert_encoder"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD DATA AND SPLIT
# ==========================================

print("Loading dataset...")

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

print(f"Training CVs: {len(X_train)}")
print(f"Test CVs: {len(X_test)}")
print(f"Number of categories: {y.nunique()}")


# ==========================================
# 3. TF-IDF WORD + CHARACTER
# ==========================================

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

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

X_train_tfidf = normalize(X_train_tfidf, norm="l2")
X_test_tfidf = normalize(X_test_tfidf, norm="l2")

print("TF-IDF dimension:", X_train_tfidf.shape[1])


# ==========================================
# 4. SENTENCE-BERT EMBEDDINGS
# ==========================================

print("\nLoading Sentence-BERT...")

encoder = SentenceTransformer(str(ENCODER_PATH))

print("\nEncoding training CVs...")

X_train_sbert = encoder.encode(
    X_train.tolist(),
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True
)

print("\nEncoding test CVs...")

X_test_sbert = encoder.encode(
    X_test.tolist(),
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True
)

print("SBERT dimension:", X_train_sbert.shape[1])

X_train_sbert = csr_matrix(X_train_sbert)
X_test_sbert = csr_matrix(X_test_sbert)


# ==========================================
# 5. WEIGHT EXPERIMENTS
# ==========================================

experiments = [
    ("Baseline", 1.0, 1.0),
    ("H1_A_SBERT_0.5", 1.0, 0.5),
    ("H1_B_SBERT_2.0", 1.0, 2.0)
]

results = []

for name, tfidf_weight, sbert_weight in experiments:

    print("\n" + "=" * 55)
    print("Experiment:", name)
    print("TF-IDF weight:", tfidf_weight)
    print("SBERT weight:", sbert_weight)
    print("=" * 55)

    X_train_hybrid = hstack([
        X_train_tfidf * tfidf_weight,
        X_train_sbert * sbert_weight
    ], format="csr")

    X_test_hybrid = hstack([
        X_test_tfidf * tfidf_weight,
        X_test_sbert * sbert_weight
    ], format="csr")

    classifier = LinearSVC(
        C=1,
        class_weight="balanced",
        max_iter=5000,
        random_state=42
    )

    classifier.fit(X_train_hybrid, y_train)

    y_pred = classifier.predict(X_test_hybrid)

    accuracy = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    weighted_f1 = f1_score(y_test, y_pred, average="weighted")

    results.append({
        "Experiment": name,
        "TFIDF_Weight": tfidf_weight,
        "SBERT_Weight": sbert_weight,
        "Accuracy": accuracy,
        "F1_Macro": macro_f1,
        "F1_Weighted": weighted_f1
    })

    print(f"\nAccuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")

    print("\nClassification report:")
    print(classification_report(
        y_test,
        y_pred,
        zero_division=0
    ))


# ==========================================
# 6. SAVE COMPARISON
# ==========================================

results_df = pd.DataFrame(results)

output_path = REPORT_DIR / "hybrid_weight_experiments.csv"

results_df.to_csv(output_path, index=False)

print("\n" + "=" * 55)
print("FINAL COMPARISON")
print("=" * 55)

print(results_df.to_string(index=False))

print("\nResults saved to:", output_path)
