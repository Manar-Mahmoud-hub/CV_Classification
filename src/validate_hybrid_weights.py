
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix, hstack
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.pipeline import FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score

from sentence_transformers import SentenceTransformer


# ==========================================
# 1. PATHS AND CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "resumes_clean.csv"
ENCODER_PATH = BASE_DIR / "models" / "sentence_bert_encoder"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD DATA
# ==========================================

print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH)

X = df["Resume_clean"].fillna("").astype(str)
y = df["Category"]

# Keep the original split: CV uses training data only.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print(f"Training samples: {len(X_train)}")
print("Original test set will NOT be used in this experiment.")


# ==========================================
# 3. LOAD SENTENCE-BERT
# ==========================================

print("\nLoading Sentence-BERT encoder...")

encoder = SentenceTransformer(str(ENCODER_PATH))

print("Encoding training resumes...")

X_sbert = encoder.encode(
    X_train.tolist(),
    batch_size=32,
    show_progress_bar=True,
    normalize_embeddings=True
)

X_sbert = np.asarray(X_sbert)


# ==========================================
# 4. CROSS-VALIDATION
# ==========================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

weights = {
    "Baseline_Sbert_1.0": 1.0,
    "H1_A_Sbert_0.5": 0.5
}

results = []

print("\nStarting 5-fold cross-validation...")


for fold, (train_idx, val_idx) in enumerate(
    cv.split(X_train, y_train), start=1
):

    print(f"\n========== FOLD {fold}/5 ==========")

    X_fold_train = X_train.iloc[train_idx]
    X_fold_val = X_train.iloc[val_idx]

    y_fold_train = y_train.iloc[train_idx]
    y_fold_val = y_train.iloc[val_idx]

    # Fresh TF-IDF vectorizers for every fold.
    # They are fitted only on the fold's training documents.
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

    print("Fitting TF-IDF...")

    X_tfidf_train = tfidf.fit_transform(X_fold_train)
    X_tfidf_val = tfidf.transform(X_fold_val)

    X_tfidf_train = normalize(X_tfidf_train, norm="l2")
    X_tfidf_val = normalize(X_tfidf_val, norm="l2")

    # Sentence-BERT embeddings corresponding to this fold.
    X_sbert_train = csr_matrix(X_sbert[train_idx])
    X_sbert_val = csr_matrix(X_sbert[val_idx])

    for experiment_name, sbert_weight in weights.items():

        print(f"Training {experiment_name}...")

        X_train_hybrid = hstack([
            X_tfidf_train,
            X_sbert_train * sbert_weight
        ]).tocsr()

        X_val_hybrid = hstack([
            X_tfidf_val,
            X_sbert_val * sbert_weight
        ]).tocsr()

        model = LinearSVC(
            C=1,
            class_weight="balanced",
            max_iter=5000,
            random_state=42
        )

        model.fit(X_train_hybrid, y_fold_train)

        predictions = model.predict(X_val_hybrid)

        accuracy = accuracy_score(y_fold_val, predictions)

        macro_f1 = f1_score(
            y_fold_val,
            predictions,
            average="macro",
            zero_division=0
        )

        weighted_f1 = f1_score(
            y_fold_val,
            predictions,
            average="weighted",
            zero_division=0
        )

        results.append({
            "Experiment": experiment_name,
            "Fold": fold,
            "Accuracy": accuracy,
            "Macro_F1": macro_f1,
            "Weighted_F1": weighted_f1
        })

        print(
            f"Accuracy: {accuracy:.4f} | "
            f"Macro F1: {macro_f1:.4f} | "
            f"Weighted F1: {weighted_f1:.4f}"
        )


# ==========================================
# 5. SAVE FOLD RESULTS
# ==========================================

results_df = pd.DataFrame(results)

fold_path = REPORT_DIR / "hybrid_weight_cv_folds.csv"
results_df.to_csv(fold_path, index=False)


# ==========================================
# 6. SUMMARY
# ==========================================

summary = results_df.groupby("Experiment").agg(
    Accuracy_Mean=("Accuracy", "mean"),
    Accuracy_Std=("Accuracy", "std"),
    Macro_F1_Mean=("Macro_F1", "mean"),
    Macro_F1_Std=("Macro_F1", "std"),
    Weighted_F1_Mean=("Weighted_F1", "mean"),
    Weighted_F1_Std=("Weighted_F1", "std")
).reset_index()

summary_path = REPORT_DIR / "hybrid_weight_cv_results.csv"
summary.to_csv(summary_path, index=False)

print("\n========== CROSS-VALIDATION SUMMARY ==========")
print(summary.to_string(index=False))

print(f"\nFold results saved to: {fold_path}")
print(f"Summary saved to: {summary_path}")
