import joblib
import glob
import os

def show_params(obj):
    if hasattr(obj, "get_params"):
        params = obj.get_params()
        keys = [
            "ngram_range", "max_features", "min_df", "max_df",
            "sublinear_tf", "C", "class_weight", "max_iter"
        ]
        return {k: params[k] for k in keys if k in params}
    return {}

for path in sorted(glob.glob("models/*.joblib")):
    print("\n" + "=" * 65)
    print(os.path.basename(path))

    try:
        model = joblib.load(path)

        if isinstance(model, dict):
            print("Type : Modèle hybride")
            print("TF-IDF weight :", model.get("tfidf_weight"))
            print("SBERT weight :", model.get("sbert_weight"))
            print("Classifieur :", type(model["classifier"]).__name__)
            print("Paramètres :", show_params(model["classifier"]))
            print("Dimensions des classes :", len(model["classifier"].classes_))

        elif hasattr(model, "steps"):
            print("Type : Pipeline")
            for name, step in model.steps:
                print(f"\nÉtape : {name} ({type(step).__name__})")

                if hasattr(step, "transformer_list"):
                    for subname, transformer in step.transformer_list:
                        print(f"  Vectorisation : {subname}")
                        print("  Paramètres :", show_params(transformer))
                else:
                    print("  Paramètres :", show_params(step))

                if hasattr(step, "classes_"):
                    print("  Nombre de classes :", len(step.classes_))

        else:
            print("Type :", type(model).__name__)
            print("Paramètres :", show_params(model))
            if hasattr(model, "classes_"):
                print("Nombre de classes :", len(model.classes_))

    except Exception as e:
        print("Erreur :", e)
