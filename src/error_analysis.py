
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split

# 1. Charger les données
df = pd.read_csv("data/processed/resumes_clean.csv")

X = df["Resume_clean"]
y = df["Category"]

# 2. Reproduire le même découpage
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 3. Charger le modèle optimisé
model = joblib.load(
    "models/optimized_resume_classifier.joblib"
)

# 4. Effectuer les prédictions
y_pred = model.predict(X_test)

# 5. Construire un tableau des résultats
results = pd.DataFrame({
    "Resume": X_test.values,
    "Real_Category": y_test.values,
    "Predicted_Category": y_pred
})

# 6. Extraire les erreurs
errors = results[
    results["Real_Category"] != results["Predicted_Category"]
].copy()

# 7. Afficher les catégories les plus confondues
confusions = (
    errors.groupby(
        ["Real_Category", "Predicted_Category"]
    )
    .size()
    .reset_index(name="Count")
    .sort_values("Count", ascending=False)
)

print("\n===== TOP 15 DES CONFUSIONS =====")
print(confusions.head(15).to_string(index=False))

# 8. Sauvegarder les résultats
import os
os.makedirs("reports", exist_ok=True)

errors.to_csv(
    "reports/classification_errors.csv",
    index=False
)

confusions.to_csv(
    "reports/category_confusions.csv",
    index=False
)

print("\nFichiers d'analyse sauvegardés dans reports/")

# 9. Examiner les principales confusions

pairs_to_inspect = [
    ("ARTS", "TEACHER"),
    ("CONSULTANT", "PUBLIC-RELATIONS"),
    ("SALES", "APPAREL"),
    ("FINANCE", "ACCOUNTANT"),
    ("SALES", "BUSINESS-DEVELOPMENT")
]

print("\n===== EXEMPLES DE CV MAL CLASSÉS =====")

for real_cat, predicted_cat in pairs_to_inspect:

    examples = errors[
        (errors["Real_Category"] == real_cat) &
        (errors["Predicted_Category"] == predicted_cat)
    ]

    print(f"\n{real_cat} -> {predicted_cat}")
    print("-" * 60)

    if examples.empty:
        print("Aucun exemple trouvé.")
        continue

    for i, (_, row) in enumerate(examples.head(2).iterrows(), 1):
        print(f"\nExemple {i}:")
        print(row["Resume"][:800])
        print("\n...")
