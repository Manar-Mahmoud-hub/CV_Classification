
import pandas as pd

# Charger les erreurs
df = pd.read_csv("reports/sentence_bert_errors.csv")

# Confusions à examiner
pairs = [
    ("ARTS", "TEACHER"),
    ("FITNESS", "HEALTHCARE"),
    ("PUBLIC-RELATIONS", "DIGITAL-MEDIA"),
    ("APPAREL", "SALES"),
    ("PUBLIC-RELATIONS", "BANKING"),
]

for real, predicted in pairs:

    subset = df[
        (df["Real_Category"] == real) &
        (df["Predicted_Category"] == predicted)
    ]

    print("\n" + "=" * 80)
    print(f"RÉEL : {real} --> PRÉDIT : {predicted}")
    print(f"Nombre d'erreurs : {len(subset)}")
    print("=" * 80)

    for i, (_, row) in enumerate(subset.head(2).iterrows(), 1):
        print(f"\n--- CV {i} ---")
        print(row["Resume"][:1500])
        print("\n")
