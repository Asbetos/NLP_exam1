# ------------------------Libraries------------------------------------
import re
import html
import pandas as pd
import numpy as np
import pickle
from joblib import dump

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import cohen_kappa_score, f1_score
from sklearn.feature_selection import chi2
from sklearn.base import BaseEstimator, TransformerMixin
from scipy.sparse import hstack, csr_matrix

nickname = 'Dora'
# ----------------------------------------------------------------------

# ── 1. TEXT CLEANING ──────────────────────────────────────────────────
def clean_text(text):
    text = html.unescape(str(text))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.lower()

# ── 2. META FEATURES ─────────────────────────────────────────────────
class MetaFeatureExtractor(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        feats = []
        for text in X:
            t = str(text)
            tokens = t.split()
            n_chars     = len(t)
            n_tokens    = len(tokens)
            avg_tok     = np.mean([len(w) for w in tokens]) if tokens else 0
            digit_ratio = sum(c.isdigit() for c in t) / (n_chars + 1)
            punct_ratio = sum(not c.isalnum() and not c.isspace() for c in t) / (n_chars + 1)
            has_ap      = int(bool(re.search(r"\(ap\)|ap -", t, re.I)))
            has_reuters = int(bool(re.search(r"reuters", t, re.I)))
            has_afp     = int(bool(re.search(r"\(afp\)|afp -", t, re.I)))
            has_score   = int(bool(re.search(r"\b\d{1,3}-\d{1,3}\b", t)))
            feats.append([n_chars, n_tokens, avg_tok,
                          digit_ratio, punct_ratio,
                          has_ap, has_reuters, has_afp, has_score])
        return csr_matrix(np.array(feats, dtype=np.float32))

# ── 3. SUPERVISED TERM WEIGHTING ─────────────────────────────────────
class SupervisedTermWeighting(BaseEstimator, TransformerMixin):
    def fit(self, X, y):
        scores, _ = chi2(X, y)
        scores = np.nan_to_num(scores, nan=0.0, posinf=0.0)
        max_s = scores.max()
        self.weights_ = (scores / max_s) if max_s > 0 else scores
        return self

    def transform(self, X):
        return X.multiply(self.weights_)

# ── 4. HYBRID VECTORIZER ─────────────────────────────────────────────
class HybridVectorizerWithSTW(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.word_vec = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 3),
            min_df=2,
            max_df=0.95,
            sublinear_tf=True,
            strip_accents="unicode",
            max_features=100000,       # cap vocabulary for speed
        )
        self.char_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=5,                  # raised from 3 → much smaller vocab
            max_df=0.95,
            sublinear_tf=True,
            max_features=50000,        # cap for speed
        )
        self.meta = MetaFeatureExtractor()
        self.stw  = SupervisedTermWeighting()

    def _clean(self, X):
        return [clean_text(t) for t in X]

    def fit(self, X, y=None):
        Xc       = self._clean(X)
        w_feat   = self.word_vec.fit_transform(Xc)
        c_feat   = self.char_vec.fit_transform(Xc)
        m_feat   = self.meta.fit_transform(Xc)
        combined = hstack([w_feat, c_feat, m_feat])
        if y is not None:
            self.stw.fit(combined, y)
        else:
            self.stw.weights_ = np.ones(combined.shape[1], dtype=np.float32)
        return self

    def transform(self, X):
        Xc       = self._clean(X)
        w_feat   = self.word_vec.transform(Xc)
        c_feat   = self.char_vec.transform(Xc)
        m_feat   = self.meta.transform(Xc)
        combined = hstack([w_feat, c_feat, m_feat])
        return self.stw.transform(combined)

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)

# ── 5. DATA I/O ───────────────────────────────────────────────────────
def read_data(path):
    return pd.read_excel(path)

def split(df, split_val="test"):
    train_df = df[df["split"] == "train"]
    test_df  = df[df["split"] == split_val]
    return train_df, test_df

# ── 6. TRAINING ───────────────────────────────────────────────────────
def model_training(train_df, label_encoder):
    train_df = train_df.copy()
    train_df["Text"]      = train_df["Text"].astype(str)
    train_df["Label_enc"] = label_encoder.fit_transform(train_df["Label"])
    y_train = train_df["Label_enc"].values

    vectorizer = HybridVectorizerWithSTW()
    X_train    = vectorizer.fit_transform(train_df["Text"], y_train)

    # SGDClassifier with modified_huber loss:
    #  - equivalent to a soft-margin SVM but trains in a single pass (O(n))
    #  - supports n_jobs for parallel computation on all CPU cores
    #  - no internal cross-validation overhead (unlike CalibratedClassifierCV)
    #  - class_weight="balanced" handles label imbalance for better macro-F1
    model = SGDClassifier(
        loss="modified_huber",
        penalty="elasticnet",
        alpha=1e-4,
        l1_ratio=0.15,
        max_iter=200,
        tol=1e-4,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,                     # use all available CPU cores
        early_stopping=False,
    )
    model.fit(X_train, y_train)

    return model, vectorizer

# ── 7. TESTING ────────────────────────────────────────────────────────
def model_testing(model, vectorizer, test_df):
    test_df        = test_df.copy()
    test_df["Text"] = test_df["Text"].astype(str)
    X_test         = vectorizer.transform(test_df["Text"])
    return model.predict(X_test)

# ── 8. METRICS ────────────────────────────────────────────────────────
def metrics(predictions, test_df):
    kappa = cohen_kappa_score(
        test_df["Label"], predictions, weights="quadratic"
    )
    f1 = f1_score(test_df["Label"], predictions, average="macro")
    return 0.5 * kappa + 0.5 * f1

# ── 9. SAVE ARTIFACTS ─────────────────────────────────────────────────
def save_model(model):
    with open(f"{nickname}_model.pickle", "wb") as f:
        pickle.dump(model, f)

def save_vectorizer(vectorizer):
    dump(vectorizer, f"{nickname}_vectorizer.joblib")

def save_label_encoder(label_encoder):
    dump(label_encoder, f"{nickname}_labelencoder.joblib")

# ── 10. MAIN ──────────────────────────────────────────────────────────
def main():
    df = read_data(path="../Data/train.xlsx")
    train_df, test_df = split(df, split_val="test")

    label_encoder = LabelEncoder()

    model, vectorizer = model_training(train_df, label_encoder)

    predictions  = model_testing(model, vectorizer, test_df)
    predictions  = label_encoder.inverse_transform(predictions)
    metric_score = metrics(predictions, test_df)

    print(f"Metric score: {metric_score}")

    save_model(model)
    save_vectorizer(vectorizer)
    save_label_encoder(label_encoder)

if __name__ == "__main__":
    main()
