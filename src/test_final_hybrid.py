
import joblib
import numpy as np

from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import normalize
from scipy.sparse import csr_matrix, hstack

# ==========================================
# 1. LOAD SAVED MODELS
# ==========================================

print("Loading hybrid classifier...")

saved_model = joblib.load("models/hybrid_classifier_C2.joblib")

tfidf = saved_model["tfidf"]
classifier = saved_model["classifier"]

print("Loading Sentence-BERT encoder...")

encoder = SentenceTransformer("models/sentence_bert_encoder")

# ==========================================
# 2. TEST RESUME
# ==========================================

resume_text = """
Data Science student with experience in Python,
SQL, Machine Learning, Deep Learning and Power BI.

Developed machine learning models using Scikit-learn,
Random Forest, XGBoost and data preprocessing techniques.

Knowledge of data analysis, data visualization,
database management and statistical modeling.
"""

# ==========================================
# 3. TF-IDF FEATURES
# ==========================================

X_tfidf = tfidf.transform([resume_text])
X_tfidf = normalize(X_tfidf, norm="l2")

# ==========================================
# 4. SENTENCE-BERT FEATURES
# ==========================================

X_sbert = encoder.encode(
    [resume_text],
    convert_to_numpy=True,
    normalize_embeddings=True
)

X_sbert = csr_matrix(X_sbert)

# ==========================================
# 5. HYBRID FEATURES
# ==========================================

X_hybrid = hstack([
    X_tfidf * saved_model["tfidf_weight"],
    X_sbert * saved_model["sbert_weight"]
], format="csr")

# ==========================================
# 6. PREDICTION
# ==========================================

prediction = classifier.predict(X_hybrid)

scores = classifier.decision_function(X_hybrid)

best_indices = np.argsort(scores[0])[::-1][:5]

print("\n========== PREDICTION RESULT ==========")

print("Predicted category:", prediction[0])

print("\nTop 5 categories:")

for index in best_indices:
    print(
        classifier.classes_[index],
        "->",
        round(float(scores[0][index]), 4)
    )

print("\nFeature dimensions:", X_hybrid.shape[1])
print("\nPrediction completed successfully!")

