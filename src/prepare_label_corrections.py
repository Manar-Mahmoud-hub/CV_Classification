
import pandas as pd
from pathlib import Path

audit_path = Path("reports/audit/arts_to_review.csv")
output_path = Path("reports/audit/arts_corrections_proposed.csv")

df = pd.read_csv(audit_path)

corrections = {
    14879257: "TEACHER",
    15265464: "TEACHER",
    18319061: "TEACHER",
    21867728: "DIGITAL-MEDIA",
    23752500: "TEACHER",
    33344933: "TEACHER",
    38115035: "HEALTHCARE",
    46055835: "TEACHER",
    53227466: "INFORMATION-TECHNOLOGY",
    73030450: "ENGINEERING",
}

df["Proposed_Category"] = df["ID"].map(corrections)

df["Needs_Validation"] = df["ID"].isin([
    21867728,
    73030450
])

df["Correction_Reason"] = (
    "La catégorie proposée correspond davantage "
    "au métier principal décrit dans le CV."
)

df.to_csv(output_path, index=False, encoding="utf-8-sig")

print("Corrections proposées :", len(df))
print("Fichier créé :", output_path)
print("\nRépartition des catégories proposées :")
print(df["Proposed_Category"].value_counts())
