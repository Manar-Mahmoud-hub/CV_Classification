
import pandas as pd
import numpy as np
import joblib
import os

from sentence_transformers import SentenceTransformer

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score
)

from scipy.sparse import csr_matrix, hstack
from sklearn.preprocessing import normalize


# ==========================================
# 1. CHARGEMENT DES DONNEES
# ==========================================

print("Chargement du dataset...")

df = pd.read_csv("data/processed/resumes_clean.csv")

X = df["Resume_clean"].fillna("").astype(str)
y = df["Category"]

print("Nombre total de CV :", len(df))
print("Nombre de catégories :", y.nunique())


# ==========================================
# 2. MEME DIVISION TRAIN / TEST
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nNombre de CV de test :", len(X_test))


# ==========================================
# 3. CHARGEMENT DU MODELE HYBRIDE
# ==========================================

print("\nChargement du modèle hybride...")

model_data = joblib.load("models/hybrid_classifier.joblib")

tfidf = model_data["tfidf"]
classifier = model_data["classifier"]

tfidf_weight = model_data["tfidf_weight"]
sbert_weight = model_data["sbert_weight"]


# ==========================================
# 4. GENERATION DES REPRESENTATIONS TF-IDF
# ==========================================

print("\nConstruction des vecteurs TF-IDF...")

X_train_tfidf = tfidf.transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

X_train_tfidf = normalize(X_train_tfidf, norm="l2")
X_test_tfidf = normalize(X_test_tfidf, norm="l2")


# ==========================================
# 5. GENERATION DES EMBEDDINGS SENTENCE-BERT
# ==========================================

print("\nChargement de Sentence-BERT...")

encoder = SentenceTransformer("models/sentence_bert_encoder")

print("\nGénération des embeddings de test...")

X_test_sbert = encoder.encode(
    X_test.tolist(),
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True
)

X_test_sbert = csr_matrix(X_test_sbert)


# ==========================================
# 6. FUSION DES REPRESENTATIONS
# ==========================================

print("\nFusion des représentations...")

X_test_hybrid = hstack(
    [
        X_test_tfidf * tfidf_weight,
        X_test_sbert * sbert_weight
    ],
    format="csr"
)

print("Dimension finale :", X_test_hybrid.shape[1])


# ==========================================
# 7. PREDICTION
# ==========================================

print("\nPrédiction des catégories...")

y_pred = classifier.predict(X_test_hybrid)


# ==========================================
# 8. EVALUATION GLOBALE
# ==========================================

accuracy = accuracy_score(y_test, y_pred)
f1_macro = f1_score(y_test, y_pred, average="macro")
f1_weighted = f1_score(y_test, y_pred, average="weighted")

print("\n========== RESULTATS MODELE HYBRIDE ==========")

print(f"Accuracy    : {accuracy:.4f}")
print(f"F1 Macro    : {f1_macro:.4f}")
print(f"F1 Weighted : {f1_weighted:.4f}")


# ==========================================
# 9. RAPPORT DE CLASSIFICATION
# ==========================================

print("\nRapport de classification :")

report = classification_report(
    y_test,
    y_pred,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()

print(report_df)


# ==========================================
# 10. MATRICE DE CONFUSION
# ==========================================

print("\nConstruction de la matrice de confusion...")

labels = sorted(y.unique())

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

cm_df = pd.DataFrame(
    cm,
    index=labels,
    columns=labels
)


# ==========================================
# 11. IDENTIFICATION DES ERREURS
# ==========================================

print("\nIdentification des CV mal classés...")

errors_df = pd.DataFrame({
    "Resume": X_test.values,
    "Real_Category": y_test.values,
    "Predicted_Category": y_pred
})

errors_df = errors_df[
    errors_df["Real_Category"] != errors_df["Predicted_Category"]
].copy()

errors_df["Resume_Length"] = errors_df["Resume"].str.len()

errors_df = errors_df.sort_values(
    by="Real_Category"
)

print("\nNombre de CV mal classés :", len(errors_df))

print("\n===== EXEMPLES DE CV MAL CLASSES =====")

for index, row in errors_df.head(10).iterrows():
    print("\n--------------------------------------")
    print("Catégorie réelle :", row["Real_Category"])
    print("Catégorie prédite :", row["Predicted_Category"])
    print("Longueur du CV :", row["Resume_Length"])
    print("Extrait du CV :")
    print(row["Resume"][:500])


# ==========================================
# 12. TOP CONFUSIONS
# ==========================================

print("\n===== TOP 15 DES CONFUSIONS =====")

confusions = []

for i, real_category in enumerate(labels):
    for j, predicted_category in enumerate(labels):

        if i != j and cm[i, j] > 0:
            confusions.append({
                "Real_Category": real_category,
                "Predicted_Category": predicted_category,
                "Count": cm[i, j]
            })

confusions_df = pd.DataFrame(confusions)

if not confusions_df.empty:

    confusions_df = confusions_df.sort_values(
        by="Count",
        ascending=False
    )

    print(confusions_df.head(15).to_string(index=False))

else:
    print("Aucune confusion détectée.")


# ==========================================
# 13. CATEGORIES LES PLUS DIFFICILES
# ==========================================

print("\n===== CATEGORIES LES PLUS DIFFICILES =====")

class_metrics = report_df.loc[
    labels,
    ["precision", "recall", "f1-score", "support"]
].copy()

class_metrics = class_metrics.sort_values(
    by="f1-score",
    ascending=True
)

print(class_metrics)


# ==========================================
# 14. SAUVEGARDE DES RESULTATS
# ==========================================

os.makedirs("reports", exist_ok=True)

errors_df.to_csv(
    "reports/hybrid_misclassified_cvs.csv",
    index=False
)

confusions_df.to_csv(
    "reports/hybrid_confusions.csv",
    index=False
)

cm_df.to_csv(
    "reports/hybrid_confusion_matrix.csv"
)

report_df.to_csv(
    "reports/hybrid_classification_report.csv"
)

class_metrics.to_csv(
    "reports/hybrid_class_metrics.csv"
)

print("\nTous les rapports ont été sauvegardés dans le dossier reports/")

print("\nAnalyse des erreurs terminée avec succès !")
