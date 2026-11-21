#l faut maintenant comprendre les erreurs du modèle.
#Nous allons passer à l'étape suivante : la visualisation et l'analyse des erreurs avec une matrice de confusion.
#Elle permettra de répondre à des questions importantes :
#- Les CV de la catégorie SALES sont-ils souvent classés BUSINESS-DEVELOPMENT ?
#- Les CV CONSULTANT sont-ils confondus avec BUSINESS-DEVELOPMENT ?
#- Quelles catégories sont les plus difficiles à distinguer ?


import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# 1. Charger les données
df = pd.read_csv("data/processed/resumes_clean.csv")

X = df["Resume_clean"]
y = df["Category"]

# 2. Reproduire exactement le même découpage
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 3. Charger le modèle optimisé
model = joblib.load("models/optimized_resume_classifier.joblib")

# 4. Prédictions
y_pred = model.predict(X_test)

# 5. Matrice de confusion
labels = sorted(y.unique())

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

plt.figure(figsize=(18, 15))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels
)

plt.title("Matrice de confusion - Classification des CV")
plt.xlabel("Catégorie prédite")
plt.ylabel("Catégorie réelle")
plt.xticks(rotation=90)
plt.yticks(rotation=0)
plt.tight_layout()

plt.savefig("reports/confusion_matrix.png", dpi=300)
plt.show()
