
import pandas as pd
import joblib
import os

from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# 1. Charger les données
df = pd.read_csv("data/processed/resumes_clean.csv")

X = df["Resume_clean"].fillna("").astype(str)
y = df["Category"]

# 2. Reproduire exactement la séparation initiale
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 3. Charger les modèles sauvegardés
encoder = SentenceTransformer("models/sentence_bert_encoder")
classifier = joblib.load("models/sentence_bert_classifier.joblib")

# 4. Générer les embeddings du test
X_test_embeddings = encoder.encode(
    X_test.tolist(),
    show_progress_bar=True,
    batch_size=32,
    convert_to_numpy=True
)

# 5. Prédictions
y_pred = classifier.predict(X_test_embeddings)

# 6. Sauvegarder les erreurs
errors = pd.DataFrame({
    "Resume": X_test.values,
    "Real_Category": y_test.values,
    "Predicted_Category": y_pred
})

errors = errors[
    errors["Real_Category"] != errors["Predicted_Category"]
]

os.makedirs("reports", exist_ok=True)
errors.to_csv(
    "reports/sentence_bert_errors.csv",
    index=False
)

# 7. Identifier les principales confusions
confusions = (
    errors.groupby(["Real_Category", "Predicted_Category"])
    .size()
    .reset_index(name="Count")
    .sort_values("Count", ascending=False)
)

confusions.to_csv(
    "reports/sentence_bert_confusions.csv",
    index=False
)

print("\n===== TOP 15 DES CONFUSIONS SENTENCE-BERT =====")
print(confusions.head(15).to_string(index=False))

# 8. Générer la matrice de confusion
labels = sorted(y.unique())

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

fig, ax = plt.subplots(figsize=(18, 16))

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=labels
)

disp.plot(
    ax=ax,
    xticks_rotation=90,
    cmap="Blues",
    colorbar=False
)

plt.title("Confusion Matrix - Sentence-BERT")
plt.tight_layout()
plt.savefig(
    "reports/sentence_bert_confusion_matrix.png",
    dpi=300
)
plt.close()

print("\nAnalyse terminée.")
print("Fichiers sauvegardés dans reports/")
