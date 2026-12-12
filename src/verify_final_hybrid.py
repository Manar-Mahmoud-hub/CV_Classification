
import joblib
from pathlib import Path

MODEL_PATH = Path("models/hybrid_classifier_C2.joblib")
ENCODER_PATH = Path("models/sentence_bert_encoder")

print("\n========== FINAL HYBRID MODEL VERIFICATION ==========\n")

# 1. Check files
print("Model exists:", MODEL_PATH.exists())
print("Sentence-BERT encoder exists:", ENCODER_PATH.exists())

# 2. Load saved model
saved_model = joblib.load(MODEL_PATH)

print("\nSaved components:", list(saved_model.keys()))

# 3. Inspect TF-IDF
tfidf = saved_model["tfidf"]

print("\nTF-IDF configuration:")

for name, vectorizer in tfidf.transformer_list:
    print(f"\n{name.upper()}")
    print("Analyzer:", vectorizer.analyzer)
    print("N-gram range:", vectorizer.ngram_range)
    print("Max features:", vectorizer.max_features)

# 4. Inspect classifier
classifier = saved_model["classifier"]

print("\nClassifier configuration:")
print("Algorithm:", type(classifier).__name__)
print("C:", classifier.C)
print("Class weight:", classifier.class_weight)
print("Max iterations:", classifier.max_iter)

# 5. Inspect hybrid parameters
print("\nHybrid configuration:")
print("TF-IDF weight:", saved_model["tfidf_weight"])
print("SBERT weight:", saved_model["sbert_weight"])
print("SVM C:", saved_model["svm_C"])

print("\nNumber of classes:", len(classifier.classes_))
print("Classes:", classifier.classes_)

# 6. Final dimensions
print("\nTF-IDF feature dimensions:",
      sum(len(vocabulary) for _, vocabulary
          in tfidf.transformer_list
          for vocabulary in [vocabulary.vocabulary_]))

print("Classifier input dimensions:", classifier.n_features_in_)

print("\n========== VERIFICATION COMPLETED ==========")
