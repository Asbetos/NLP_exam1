import argparse
import os
import re
import pickle

import numpy as np
import pandas as pd
from joblib import dump
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
import nltk

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import cohen_kappa_score, f1_score
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.svm import LinearSVC
from sklearn.ensemble import (
    VotingClassifier,
    StackingClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline

# Ensure NLTK data is available
for resource in ['wordnet', 'omw-1.4', 'stopwords']:
    try:
        nltk.data.find(f'corpora/{resource}')
    except LookupError:
        nltk.download(resource, quiet=True)

nickname = 'Dora'

# ---------------------------------------------------------------------------
# 1. ENHANCED TEXT PREPROCESSING
# ---------------------------------------------------------------------------
lemmatizer = WordNetLemmatizer()
STOP_WORDS = set(stopwords.words('english'))
# Keep negation words – they are important for sentiment/classification
NEGATION_WORDS = {
    'no', 'not', 'nor', 'neither', 'never', 'nobody',
    'nothing', 'nowhere', "don't", "doesn't", "didn't",
    "won't", "wouldn't", "couldn't", "shouldn't", "isn't",
    "aren't", "wasn't", "weren't", "haven't", "hasn't",
    "hadn't", "can't", "cannot",
}
STOP_WORDS -= NEGATION_WORDS


def preprocess_text(text: str) -> str:
    """Robust text preprocessing for feature engineering."""
    if pd.isna(text) or not isinstance(text, str):
        return ""
    # Strip HTML tags
    text = re.sub(r"<[^>]+>", " ", text)
    text = str(text).strip().lower()
    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    # Remove email addresses
    text = re.sub(r"\S+@\S+", " ", text)
    # Handle contractions (basic)
    text = re.sub(r"n't", " not", text)
    text = re.sub(r"'re", " are", text)
    text = re.sub(r"'s", " is", text)
    text = re.sub(r"'d", " would", text)
    text = re.sub(r"'ll", " will", text)
    text = re.sub(r"'ve", " have", text)
    text = re.sub(r"'m", " am", text)
    # Replace numbers with placeholder
    text = re.sub(r"\d+", " NUM ", text)
    # Keep only letters and spaces
    text = re.sub(r"[^a-z\s]", " ", text)
    # Lemmatize and remove stop words
    tokens = text.split()
    tokens = [
        lemmatizer.lemmatize(w)
        for w in tokens
        if w not in STOP_WORDS and len(w) > 1
    ]
    return " ".join(tokens)


# ---------------------------------------------------------------------------
# 2. FEATURE ENGINEERING
# ---------------------------------------------------------------------------
def build_features(df, vectorizer_word=None, vectorizer_char=None, fit=False):
    """
    Build a rich feature matrix by combining:
      - Word-level TF-IDF (uni+bi+trigrams)
      - Char-level TF-IDF (char n-grams 2-5)
      - Hand-crafted numeric features
    """
    from scipy.sparse import hstack, csr_matrix

    texts = df['processed_text']
    raw_texts = df['Text'].astype(str)

    # --- TF-IDF Word ---
    if vectorizer_word is None:
        vectorizer_word = TfidfVectorizer(
            ngram_range=(1, 3),
            max_features=80000,
            min_df=2,
            max_df=0.95,
            sublinear_tf=True,
            strip_accents='unicode',
            token_pattern=r'(?u)\b\w+\b',
        )
    if fit:
        X_word = vectorizer_word.fit_transform(texts)
    else:
        X_word = vectorizer_word.transform(texts)

    # --- TF-IDF Char ---
    if vectorizer_char is None:
        vectorizer_char = TfidfVectorizer(
            analyzer='char_wb',
            ngram_range=(2, 5),
            max_features=80000,
            min_df=2,
            max_df=0.95,
            sublinear_tf=True,
        )
    if fit:
        X_char = vectorizer_char.fit_transform(texts)
    else:
        X_char = vectorizer_char.transform(texts)

    # --- Hand-crafted features ---
    text_len = raw_texts.str.len().values.reshape(-1, 1)
    word_count = raw_texts.str.split().str.len().fillna(0).values.reshape(-1, 1)
    avg_word_len = (text_len / (word_count + 1))
    upper_ratio = raw_texts.apply(
        lambda x: sum(1 for c in x if c.isupper()) / (len(x) + 1)
    ).values.reshape(-1, 1)
    punct_count = raw_texts.str.count(r'[^\w\s]').values.reshape(-1, 1)
    excl_count = raw_texts.str.count(r'!').values.reshape(-1, 1)
    quest_count = raw_texts.str.count(r'\?').values.reshape(-1, 1)
    num_count = raw_texts.str.count(r'\d+').values.reshape(-1, 1)
    unique_word_ratio = raw_texts.apply(
        lambda x: len(set(x.lower().split())) / (len(x.lower().split()) + 1)
    ).values.reshape(-1, 1)
    sentence_count = raw_texts.str.count(r'[.!?]+').values.reshape(-1, 1)

    numeric_feats = np.hstack([
        text_len, word_count, avg_word_len, upper_ratio,
        punct_count, excl_count, quest_count, num_count,
        unique_word_ratio, sentence_count,
    ])
    # Scale numeric features to [0, 1] range (simple min-max)
    nmin = numeric_feats.min(axis=0, keepdims=True)
    nmax = numeric_feats.max(axis=0, keepdims=True)
    numeric_feats = (numeric_feats - nmin) / (nmax - nmin + 1e-8)

    X = hstack([X_word, X_char, csr_matrix(numeric_feats)])

    return X, vectorizer_word, vectorizer_char


# ---------------------------------------------------------------------------
# 3. MODEL: Stacking Ensemble
# ---------------------------------------------------------------------------
def build_model():
    """
    Stacking ensemble:
      - Base: Calibrated LinearSVC, Logistic Regression, SGD
      - Meta: Logistic Regression (soft voting via stacking)
    """
    svc = CalibratedClassifierCV(
        LinearSVC(
            C=1.0,
            max_iter=5000,
            class_weight='balanced',
            loss='squared_hinge',
            dual='auto',
        ),
        cv=2,           # was 3 → 2 (fewer internal fits)
        method='sigmoid',
    )

    lr = LogisticRegression(
        C=5.0,
        max_iter=1000,   # was 3000 — lbfgs converges fast
        solver='lbfgs',
        class_weight='balanced',
        multi_class='multinomial',
    )

    sgd = CalibratedClassifierCV(
        SGDClassifier(
            loss='modified_huber',
            alpha=1e-4,
            max_iter=2000,
            class_weight='balanced',
            random_state=42,
        ),
        cv=2,            # was 3 → 2
        method='sigmoid',
    )

    lr2 = LogisticRegression(
        C=1.0,
        max_iter=1000,   # was 2000
        solver='saga',
        class_weight='balanced',
        multi_class='multinomial',
        penalty='l1',
    )

    model = StackingClassifier(
        estimators=[
            ('svc', svc),
            ('lr', lr),
            ('sgd', sgd),
            ('lr2', lr2),
        ],
        final_estimator=LogisticRegression(
            C=1.0, max_iter=1000, solver='lbfgs', multi_class='multinomial'
        ),
        cv=3,            # was 5 → 3 (biggest internal speedup)
        stack_method='predict_proba',
        n_jobs=-1,
        passthrough=False,
    )
    return model


# ---------------------------------------------------------------------------
# 4. METRIC
# ---------------------------------------------------------------------------
def metric_score(y_true, y_pred):
    kappa = cohen_kappa_score(y_true, y_pred, weights='quadratic')
    f1 = f1_score(y_true, y_pred, average='macro')
    return 0.5 * kappa + 0.5 * f1


# ---------------------------------------------------------------------------
# 5. MAIN TRAINING PIPELINE
# ---------------------------------------------------------------------------
def main():
    # --- Read & split ---
    df = pd.read_excel("../Data/train.xlsx")
    train_df = df[df['split'] == 'train'].copy()
    test_df = df[df['split'] == 'test'].copy()

    print(f"Train size: {len(train_df)}, Test size: {len(test_df)}")
    print(f"Label distribution (train):\n{train_df['Label'].value_counts()}")

    # --- Preprocess ---
    train_df['processed_text'] = train_df['Text'].astype(str).apply(preprocess_text)
    test_df['processed_text'] = test_df['Text'].astype(str).apply(preprocess_text)

    # --- Encode labels ---
    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(train_df['Label'])
    y_test = label_encoder.transform(test_df['Label'])

    print(f"Classes: {label_encoder.classes_}")

    # --- Build features ---
    X_train, vec_word, vec_char = build_features(train_df, fit=True)
    X_test, _, _ = build_features(
        test_df, vectorizer_word=vec_word, vectorizer_char=vec_char, fit=False
    )

    print(f"Feature matrix shape: {X_train.shape}")

    # --- Cross-validation sanity check (OPTIONAL — skip for speed) ---
    # Uncomment below only when you want to validate; it ~5x the total runtime
    # skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    # cv_scores = []
    # for fold, (tr_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
    #     fold_model = build_model()
    #     fold_model.fit(X_train[tr_idx], y_train[tr_idx])
    #     preds = fold_model.predict(X_train[val_idx])
    #     score = metric_score(y_train[val_idx], preds)
    #     cv_scores.append(score)
    #     print(f"  Fold {fold+1}: {score:.4f}")
    # print(f"  CV Mean: {np.mean(cv_scores):.4f} ± {np.std(cv_scores):.4f}")

    # --- Train final model on full training data ---
    model = build_model()
    model.fit(X_train, y_train)

    # --- Evaluate ---
    train_preds = model.predict(X_train)
    test_preds = model.predict(X_test)

    train_score = metric_score(y_train, train_preds)
    test_score = metric_score(y_test, test_preds)

    print(f"\nTrain metric_score: {train_score:.4f}")
    print(f"Test  metric_score: {test_score:.4f}")

    # --- Save artifacts ---
    # os.makedirs(model_path, exist_ok=True)

    dump(label_encoder, f'{nickname}_labelencoder.joblib')

    # Save both vectorizers together
    dump(
        {'word': vec_word, 'char': vec_char},
        f'{nickname}_vectorizer.joblib')


    with open(f'{nickname}_model.pickle', 'wb') as f:
        pickle.dump(model, f)

    # # Save metrics
    # with open(os.path.join(model_path, 'metrics.csv'), 'w') as f:
    #     f.write(f"Train: {train_score:.4f}\nTest: {test_score:.4f}\n")
    #     f.write(f"CV: {np.mean(cv_scores):.4f} ± {np.std(cv_scores):.4f}\n")

    print("\n✓ All artifacts saved.")


# ---------------------------------------------------------------------------
if __name__ == '__main__':
    main()