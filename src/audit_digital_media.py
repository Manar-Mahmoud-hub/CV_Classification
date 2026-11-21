
from pathlib import Path
import html
import re
import joblib
import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize
from sklearn.metrics import classification_report
from scipy.sparse import csr_matrix, hstack


# ==================================================
# 1. CHEMINS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "data" / "raw" / "resume_dataset" / "Resume.csv"
)

MODEL_PATH = (
    BASE_DIR / "models" / "hybrid_classifier.joblib"
)

ENCODER_PATH = (
    BASE_DIR / "models" / "sentence_bert_encoder"
)

OUTPUT_DIR = (
    BASE_DIR / "reports" / "audit"
)

TARGET_CATEGORY = "DIGITAL-MEDIA"


# ==================================================
# 2. PRETRAITEMENT IDENTIQUE AU SCRIPT INITIAL
# ==================================================

def clean_text(text):

    if pd.isna(text):
        return ""

    text = html.unescape(str(text))

    text = re.sub(r"<[^>]+>", " ", text)

    text = text.lower()

    text = re.sub(
        r"https?://\S+|www\.\S+",
        " ",
        text
    )

    text = re.sub(
        r"\b[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}\b",
        " ",
        text
    )

    text = re.sub(r"\s+", " ", text).strip()

    return text


# ==================================================
# 3. CHARGEMENT DES DONNEES
# ==================================================

print("Chargement du dataset original...")

df = pd.read_csv(
    DATA_PATH,
    dtype={"ID": str}
)

required_columns = {
    "ID",
    "Resume_str",
    "Category"
}

if not required_columns.issubset(df.columns):
    raise ValueError(
        f"Colonnes manquantes : {required_columns}"
    )

data = df[
    ["ID", "Resume_str", "Category"]
].copy()

data["Category"] = data["Category"].str.strip()

data["Resume_clean"] = data["Resume_str"].apply(
    clean_text
)

data = data[
    data["Resume_clean"].str.len() > 0
].copy()

data = data.dropna(subset=["Category"])

data = data.reset_index(drop=True)

print("Nombre de CV conservés :", len(data))
print("Nombre de catégories :", data["Category"].nunique())


# ==================================================
# 4. REPRODUIRE LE SPLIT ORIGINAL
# ==================================================

print("\nReproduction du split initial...")

indices = np.arange(len(data))

train_indices, test_indices = train_test_split(
    indices,
    test_size=0.20,
    random_state=42,
    stratify=data["Category"]
)

test_data = data.iloc[test_indices].copy()

X_test = (
    test_data["Resume_clean"]
    .fillna("")
    .astype(str)
)

y_test = test_data["Category"]


# ==================================================
# 5. CHARGEMENT DU MODELE HYBRIDE
# ==================================================

print("\nChargement du modèle hybride...")

model_data = joblib.load(MODEL_PATH)

tfidf = model_data["tfidf"]

classifier = model_data["classifier"]

tfidf_weight = model_data["tfidf_weight"]

sbert_weight = model_data["sbert_weight"]


# ==================================================
# 6. REPRESENTATION TF-IDF
# ==================================================

print("\nTransformation TF-IDF...")

X_test_tfidf = tfidf.transform(X_test)

X_test_tfidf = normalize(
    X_test_tfidf,
    norm="l2"
)


# ==================================================
# 7. REPRESENTATION SENTENCE-BERT
# ==================================================

print("\nChargement de Sentence-BERT...")

encoder = SentenceTransformer(
    str(ENCODER_PATH)
)

print("\nGénération des embeddings...")

X_test_sbert = encoder.encode(
    X_test.tolist(),
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True
)

X_test_sbert = csr_matrix(X_test_sbert)


# ==================================================
# 8. FUSION DES REPRESENTATIONS
# ==================================================

print("\nFusion des représentations...")

X_test_hybrid = hstack(
    [
        X_test_tfidf * tfidf_weight,
        X_test_sbert * sbert_weight
    ],
    format="csr"
)


# ==================================================
# 9. PREDICTIONS
# ==================================================

print("\nPrédiction des catégories...")

y_pred = classifier.predict(X_test_hybrid)

scores = classifier.decision_function(
    X_test_hybrid
)

classes = classifier.classes_

# Indice de la catégorie prédite
pred_indices = np.argmax(scores, axis=1)

# Score de la catégorie prédite
predicted_scores = scores[
    np.arange(len(scores)),
    pred_indices
]

# Deux meilleurs scores
sorted_scores = np.sort(scores, axis=1)

# Écart entre les deux meilleurs scores
margins = sorted_scores[:, -1] - sorted_scores[:, -2]


# ==================================================
# 10. CONSTRUIRE LE RAPPORT COMPLET
# ==================================================

results = test_data[
    ["ID", "Category", "Resume_str", "Resume_clean"]
].copy()

# Corrections déjà validées lors de l'audit ARTS
validated_corrections = {
    "23752500": "TEACHER",
    "14879257": "TEACHER",
    "46055835": "TEACHER",
    "33344933": "TEACHER",
    "15265464": "TEACHER",
    "18319061": "TEACHER",
    "21867728": "DIGITAL-MEDIA",
    "53227466": "INFORMATION-TECHNOLOGY",
    "73030450": "ENGINEERING",
    "38115035": "HEALTHCARE"
}

results["Category"] = (
    results["ID"]
    .map(validated_corrections)
    .fillna(results["Category"])
)

results["Predicted_Category"] = y_pred

results["Correct_Prediction"] = (
    results["Category"] == results["Predicted_Category"]
)

results["Decision_Score"] = predicted_scores

results["Decision_Margin"] = margins

# Identifier les CV à examiner
actual_target = (
    results["Category"] == TARGET_CATEGORY
)

predicted_target = (
    results["Predicted_Category"] == TARGET_CATEGORY
)

results["Audit_Reason"] = np.select(
    [
        actual_target & predicted_target,
        actual_target & ~predicted_target,
        ~actual_target & predicted_target
    ],
    [
        "DIGITAL-MEDIA : prediction correcte",
        "DIGITAL-MEDIA : mal classe par le modele",
        "Autre categorie : predit DIGITAL-MEDIA"
    ],
    default="Non concerne"
)

audit = results[
    actual_target | predicted_target
].copy()


# ==================================================
# 11. STATISTIQUES DE DIGITAL-MEDIA
# ==================================================

actual_count = int(actual_target.sum())

predicted_count = int(predicted_target.sum())

correct_count = int(
    (actual_target & predicted_target).sum()
)

false_negative = int(
    (actual_target & ~predicted_target).sum()
)

false_positive = int(
    (~actual_target & predicted_target).sum()
)

precision = (
    correct_count / predicted_count
    if predicted_count > 0 else 0
)

recall = (
    correct_count / actual_count
    if actual_count > 0 else 0
)

f1 = (
    2 * precision * recall / (precision + recall)
    if precision + recall > 0 else 0
)

print("\n========== AUDIT DIGITAL-MEDIA ==========")

print("CV DIGITAL-MEDIA dans le test :", actual_count)

print("CV prédits DIGITAL-MEDIA :", predicted_count)

print("Prédictions correctes :", correct_count)

print("Faux négatifs :", false_negative)

print("Faux positifs :", false_positive)

print(f"Precision : {precision:.4f}")

print(f"Recall    : {recall:.4f}")

print(f"F1-score  : {f1:.4f}")


# ==================================================
# 12. AFFICHER LES CV A EXAMINER
# ==================================================

print("\n========== CV A AUDITER ==========")

for _, row in audit.iterrows():

    print("\n" + "=" * 70)

    print("ID :", row["ID"])

    print("Catégorie originale :", row["Category"])

    print("Prédiction :", row["Predicted_Category"])

    print("Correct :", row["Correct_Prediction"])

    print("Motif :", row["Audit_Reason"])

    print(
        "Marge de décision :",
        round(row["Decision_Margin"], 4)
    )

    print("\nCONTENU DU CV :\n")

    print(str(row["Resume_str"])[:2500])


# ==================================================
# 13. RAPPORT DE CLASSIFICATION
# ==================================================

print("\n========== RAPPORT DE CLASSIFICATION ==========")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)


# ==================================================
# 14. EXPORTER LES RESULTATS
# ==================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

audit_path = (
    OUTPUT_DIR / "digital_media_audit.csv"
)

summary_path = (
    OUTPUT_DIR / "digital_media_summary.csv"
)

# Export des CV concernés
audit.to_csv(
    audit_path,
    index=False,
    encoding="utf-8-sig"
)

# Export des statistiques
summary = pd.DataFrame([
    {
        "Category": TARGET_CATEGORY,
        "Actual_Count": actual_count,
        "Predicted_Count": predicted_count,
        "Correct_Count": correct_count,
        "False_Negative": false_negative,
        "False_Positive": false_positive,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1
    }
])

summary.to_csv(
    summary_path,
    index=False,
    encoding="utf-8-sig"
)

print("\n========== EXPORT TERMINE ==========")

print("Fichier détaillé :", audit_path)

print("Statistiques :", summary_path)
