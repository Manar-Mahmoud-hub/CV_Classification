
import pandas as pd
import os

# ==========================================
# 1. CHARGEMENT DES ERREURS
# ==========================================

print("Chargement des CV mal classés...")

df = pd.read_csv(
    "reports/hybrid_misclassified_cvs.csv"
)

print("Nombre total de CV mal classés :", len(df))

# ==========================================
# 2. SELECTION DES CATEGORIES
# ==========================================

categories_to_audit = [
    "ARTS",
    "APPAREL",
    "CONSULTANT"
]

audit_df = df[
    df["Real_Category"].isin(categories_to_audit)
].copy()

# ==========================================
# 3. AFFICHAGE DES CONFUSIONS
# ==========================================

print("\n========== REPARTITION DES ERREURS ==========")

summary = (
    audit_df.groupby(
        ["Real_Category", "Predicted_Category"]
    )
    .size()
    .reset_index(name="Count")
    .sort_values(
        ["Real_Category", "Count"],
        ascending=[True, False]
    )
)

print(summary.to_string(index=False))

# ==========================================
# 4. AFFICHAGE DES CV
# ==========================================

for category in categories_to_audit:

    category_df = audit_df[
        audit_df["Real_Category"] == category
    ]

    print("\n" + "=" * 70)
    print("CATEGORIE REELLE :", category)
    print("Nombre de CV mal classes :", len(category_df))
    print("=" * 70)

    for i, (_, row) in enumerate(category_df.iterrows(), 1):

        print(f"\n--- CV {i} ---")
        print("Catégorie réelle :", row["Real_Category"])
        print("Catégorie prédite :", row["Predicted_Category"])
        print("Longueur :", row["Resume_Length"])

        print("\nTEXTE DU CV :\n")
        print(row["Resume"])

        print("\n" + "-" * 70)

# ==========================================
# 5. EXPORT DES RESULTATS
# ==========================================

os.makedirs("reports/audit", exist_ok=True)

for category in categories_to_audit:

    category_df = audit_df[
        audit_df["Real_Category"] == category
    ]

    output_path = (
        f"reports/audit/{category.lower()}_audit.csv"
    )

    category_df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"Fichier sauvegardé : {output_path}")

summary.to_csv(
    "reports/audit/audit_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nAudit préparé avec succès !")
