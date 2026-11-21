
from pathlib import Path
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import normalize
from scipy.sparse import csr_matrix, hstack


# ==================================================
# 1. CHEMINS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

ORIGINAL_PATH = (
    BASE_DIR / "data" / "raw" / "resume_dataset" / "Resume.csv"
)

CORRECTED_PATH = (
    BASE_DIR / "data" / "processed" / "resumes_corrected.csv"
)

MODEL_PATH = BASE_DIR / "models" / "hybrid_classifier.joblib"

ENCODER_PATH = BASE_DIR / "models" / "sentence_bert_encoder"

OUTPUT_DIR = BASE_DIR / "reports" / "audit"


# ==================================================
# 2. CHARGEMENT DES DATASETS
# ==================================================

def load_original_dataset(path):
    """Charge le dataset brut original."""

    df = pd.read_csv(path, dtype={"ID": str})

    data = df[
        ["ID", "Resume_str", "Category"]
    ].copy()

    data["Category"] = data["Category"].str.strip()

    # Utiliser exactement le texte nettoyé déjà préparé
    # dans resumes_clean.csv est préférable.
    # Ici, on reproduit le nettoyage du dataset brut.
    import html
    import re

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

    data["Resume_clean"] = data["Resume_str"].apply(clean_text)

    data = data[
        data["Resume_clean"].str.len() > 0
    ].copy()

    data = data.dropna(subset=["Category"])

    return data.reset_index(drop=True)


def load_corrected_dataset(path):
    """Charge le dataset déjà nettoyé et corrigé."""

    data = pd.read_csv(path, dtype={"ID": str})

    required_columns = [
        "ID",
        "Resume_clean",
        "Category"
    ]

    if not all(col in data.columns for col in required_columns):
        raise ValueError(
            "Le dataset corrigé doit contenir les colonnes : "
            "ID, Resume_clean et Category."
        )

    data = data[required_columns].copy()

    data["Category"] = data["Category"].str.strip()

    return data.reset_index(drop=True)


# ==================================================
# 3. CHARGEMENT ET VERIFICATION
# ==================================================

print("=" * 60)
print("CHARGEMENT DES DATASETS")
print("=" * 60)

original = load_original_dataset(ORIGINAL_PATH)
corrected = load_corrected_dataset(CORRECTED_PATH)

if len(original) != len(corrected):
    raise ValueError("Les deux datasets n'ont pas le même nombre de CV.")

if not original["ID"].equals(corrected["ID"]):
    raise ValueError("Les identifiants des datasets diffèrent.")

if not original["Resume_clean"].equals(corrected["Resume_clean"]):
    raise ValueError("Les textes des datasets diffèrent.")

print("Dataset original :", len(original))
print("Dataset corrigé :", len(corrected))
print("Identifiants identiques : OUI")
print("Textes identiques : OUI")


# ==================================================
# 4. REPRODUIRE LE SPLIT ORIGINAL
# ==================================================

print("\n" + "=" * 60)
print("REPRODUCTION DU SPLIT ORIGINAL")
print("=" * 60)

indices = np.arange(len(original))

train_indices, test_indices = train_test_split(
    indices,
    test_size=0.20,
    random_state=42,
    stratify=original["Category"]
)

test_original = original.iloc[test_indices].copy()
test_corrected = corrected.iloc[test_indices].copy()

X_test = test_original["Resume_clean"].fillna("").astype(str)

y_test_original = test_original["Category"]
y_test_corrected = test_corrected["Category"]

print("Nombre de CV dans TRAIN :", len(train_indices))
print("Nombre de CV dans TEST :", len(test_indices))


# ==================================================
# 5. VERIFICATION DES CORRECTIONS
# ==================================================

print("\n" + "=" * 60)
print("VERIFICATION DES 13 CORRECTIONS")
print("=" * 60)

comparison = pd.DataFrame({
    "ID": test_original["ID"].values,
    "Original_Category": y_test_original.values,
    "Corrected_Category": y_test_corrected.values
})

changed = comparison[
    comparison["Original_Category"]
    != comparison["Corrected_Category"]
].copy()

print("Corrections présentes dans TEST :", len(changed))

if len(changed) != 13:
    raise ValueError(
        f"13 corrections étaient attendues dans TEST, "
        f"mais {len(changed)} ont été trouvées."
    )

print(changed.to_string(index=False))


# ==================================================
# 6. CHARGEMENT DU MODELE INITIAL
# ==================================================

print("\n" + "=" * 60)
print("CHARGEMENT DU MODELE HYBRIDE")
print("=" * 60)

model_data = joblib.load(MODEL_PATH)

tfidf = model_data["tfidf"]
classifier = model_data["classifier"]

tfidf_weight = model_data["tfidf_weight"]
sbert_weight = model_data["sbert_weight"]

print("Modèle chargé avec succès.")


# ==================================================
# 7. TRANSFORMATION TF-IDF
# ==================================================

print("\n" + "=" * 60)
print("TRANSFORMATION TF-IDF")
print("=" * 60)

X_test_tfidf = tfidf.transform(X_test)

X_test_tfidf = normalize(
    X_test_tfidf,
    norm="l2"
)

print("TF-IDF terminé.")


# ==================================================
# 8. GENERATION DES EMBEDDINGS SENTENCE-BERT
# ==================================================

print("\n" + "=" * 60)
print("GENERATION DES EMBEDDINGS SENTENCE-BERT")
print("=" * 60)

encoder = SentenceTransformer(str(ENCODER_PATH))

X_test_sbert = encoder.encode(
    X_test.tolist(),
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True
)

X_test_sbert = csr_matrix(X_test_sbert)

print("Embeddings générés :", X_test_sbert.shape)


# ==================================================
# 9. FUSION DES REPRESENTATIONS
# ==================================================

print("\n" + "=" * 60)
print("FUSION DES REPRESENTATIONS")
print("=" * 60)

X_test_hybrid = hstack(
    [
        X_test_tfidf * tfidf_weight,
        X_test_sbert * sbert_weight
    ],
    format="csr"
)

print("Dimensions finales :", X_test_hybrid.shape)


# ==================================================
# 10. PREDICTIONS
# ==================================================

print("\n" + "=" * 60)
print("PREDICTION DES CATEGORIES")
print("=" * 60)

y_pred = classifier.predict(X_test_hybrid)

print("Nombre de prédictions :", len(y_pred))


# ==================================================
# 11. COMPARAISON DES METRIQUES
# ==================================================

def calculate_metrics(y_true, y_pred):

    return {
        "Accuracy": accuracy_score(y_true, y_pred),

        "F1_Macro": f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        ),

        "F1_Weighted": f1_score(
            y_true,
            y_pred,
            average="weighted",
            zero_division=0
        )
    }


metrics_original = calculate_metrics(
    y_test_original,
    y_pred
)

metrics_corrected = calculate_metrics(
    y_test_corrected,
    y_pred
)

results = pd.DataFrame([
    {
        "Evaluation": "Etiquettes originales",
        **metrics_original
    },
    {
        "Evaluation": "Etiquettes corrigées",
        **metrics_corrected
    }
])

print("\n" + "=" * 60)
print("COMPARAISON DES METRIQUES")
print("=" * 60)

print(results.to_string(index=False))


# ==================================================
# 12. ANALYSE DES 13 CV CORRIGES
# ==================================================

print("\n" + "=" * 60)
print("ANALYSE DES 13 CV CORRIGES")
print("=" * 60)

# Les indices de changed correspondent aux positions
# dans comparison, donc dans le jeu de test.
changed_positions = comparison.index[
    comparison["Original_Category"]
    != comparison["Corrected_Category"]
].to_numpy()

changed["Prediction"] = y_pred[changed_positions]

changed["Correct_with_original_label"] = (
    changed["Prediction"] == changed["Original_Category"]
)

changed["Correct_with_corrected_label"] = (
    changed["Prediction"] == changed["Corrected_Category"]
)

print(
    changed[
        [
            "ID",
            "Original_Category",
            "Corrected_Category",
            "Prediction",
            "Correct_with_original_label",
            "Correct_with_corrected_label"
        ]
    ].to_string(index=False)
)

print(
    "\nCV correctement classés selon les anciennes étiquettes :",
    changed["Correct_with_original_label"].sum()
)

print(
    "CV correctement classés selon les nouvelles étiquettes :",
    changed["Correct_with_corrected_label"].sum()
)


# ==================================================
# 13. RAPPORT DE CLASSIFICATION
# ==================================================

print("\n" + "=" * 60)
print("RAPPORT AVEC ETIQUETTES CORRIGEES")
print("=" * 60)

report = classification_report(
    y_test_corrected,
    y_pred,
    zero_division=0
)

print(report)


# ==================================================
# 14. SAUVEGARDE DES RESULTATS
# ==================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

results.to_csv(
    OUTPUT_DIR / "corrected_labels_metrics.csv",
    index=False
)

changed.to_csv(
    OUTPUT_DIR / "corrected_labels_analysis.csv",
    index=False
)

report_df = pd.DataFrame(
    classification_report(
        y_test_corrected,
        y_pred,
        output_dict=True,
        zero_division=0
    )
).transpose()

report_df.to_csv(
    OUTPUT_DIR / "corrected_labels_classification_report.csv"
)


# ==================================================
# 15. RESUME FINAL
# ==================================================

print("\n" + "=" * 60)
print("EVALUATION TERMINEE")
print("=" * 60)

print("CV évalués :", len(y_test_corrected))
print("Corrections analysées :", len(changed))

print("\nFichiers générés :")
print(OUTPUT_DIR / "corrected_labels_metrics.csv")
print(OUTPUT_DIR / "corrected_labels_analysis.csv")
print(OUTPUT_DIR / "corrected_labels_classification_report.csv")

print("\nIMPORTANT :")
print(
    "Le modèle initial n'a pas été réentraîné. "
    "Les prédictions sont comparées aux étiquettes originales "
    "et aux étiquettes corrigées."
)
