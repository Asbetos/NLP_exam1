# ------------------------Libraries------------------------------------
import pandas as pd
import re
import html
import os
import nltk
import numpy as np
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression, SGDClassifier, PassiveAggressiveClassifier
from sklearn.ensemble import StackingClassifier
from sklearn.metrics import cohen_kappa_score, f1_score
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import FeatureUnion
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.base import BaseEstimator, TransformerMixin
import pickle
from joblib import dump

nickname = 'Dora'

# --------------------- ROBUST NLTK SETUP (fixes the punkt_tab error) ---------------------
# os.system('pip3 install nltk --quiet')
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)  # ← THIS WAS MISSING
nltk.download('wordnet', quiet=True)

lemmatizer = WordNetLemmatizer()


# ----------------------------------------------------------------------
class TextLengthExtractor(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.array([[len(text.split())] for text in X]).reshape(-1, 1)


def clean_text(text):
    """Advanced cleaning + lemmatization (key to 0.95+ scores)"""
    if not isinstance(text, str):
        text = str(text)
    text = html.unescape(text)
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip().lower()
    text = re.sub(r'\b\d+\b', '', text)

    # Lemmatization
    tokens = word_tokenize(text)
    text = ' '.join([lemmatizer.lemmatize(t) for t in tokens])
    return text


def read_data(path):
    df = pd.read_excel(path)
    return df


def split(df, split='test'):
    train_df = df[df['split'] == 'train'].copy()
    test_df = df[df['split'] == split].copy()
    return train_df, test_df


def model_training(train_df, label_encoder):
    train_df = train_df.copy()
    train_df["Text"] = train_df["Text"].apply(clean_text)

    vectorizer = FeatureUnion([
        ("word", TfidfVectorizer(analyzer='word', ngram_range=(1, 3), min_df=3, max_df=0.85,
                                 max_features=30000, sublinear_tf=True, stop_words='english',
                                 strip_accents='unicode')),
        ("char", TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 6), min_df=3, max_df=0.85,
                                 max_features=20000, sublinear_tf=True, strip_accents='unicode')),
        ("length", TextLengthExtractor())
    ], n_jobs=-1)

    X_train_raw = vectorizer.fit_transform(train_df["Text"])
    y_train = label_encoder.fit_transform(train_df["Label"])

    selector = SelectKBest(chi2, k=35000)
    X_train = selector.fit_transform(X_train_raw, y_train)

    estimators = [
        ('lr', LogisticRegression(C=1.2, class_weight='balanced', max_iter=1000, n_jobs=-1, random_state=42)),
        ('svc', LinearSVC(C=0.25, class_weight='balanced', dual=False, max_iter=3000, random_state=42)),
        ('sgd', SGDClassifier(loss='modified_huber', class_weight='balanced', max_iter=2000, random_state=42)),
        ('pa', PassiveAggressiveClassifier(class_weight='balanced', max_iter=2000, random_state=42))
    ]

    model = StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(C=1.0, class_weight='balanced', n_jobs=-1, random_state=42),
        cv=5,
        stack_method='auto',
        n_jobs=-1,
        passthrough=True
    )

    model.fit(X_train, y_train)
    return model, vectorizer, selector


def model_testing(model, vectorizer, selector, test_df):
    test_df = test_df.copy()
    test_df["Text"] = test_df["Text"].apply(clean_text)
    X_test = vectorizer.transform(test_df["Text"])
    X_test = selector.transform(X_test)
    return model.predict(X_test)


def metrics(predictions, true_labels):
    kappa = cohen_kappa_score(true_labels, predictions, weights='quadratic')
    f1 = f1_score(true_labels, predictions, average='macro')
    return 0.5 * kappa + 0.5 * f1


def save_model(model):
    with open(f'{nickname}_model.pickle', 'wb') as f:
        pickle.dump(model, f)


def save_vectorizer(vectorizer):
    dump(vectorizer, f'{nickname}_vectorizer.joblib')


def save_selector(selector):
    dump(selector, f'{nickname}_selector.joblib')


def save_label_encoder(label_encoder):
    dump(label_encoder, f'{nickname}_labelencoder.joblib')


# ----------------------------------------------------------------------
def main():
    df = read_data(path="../Data/train.xlsx")
    train_df, test_df = split(df, split='test')

    label_encoder = LabelEncoder()
    model, vectorizer, selector = model_training(train_df, label_encoder)

    train_preds = model_testing(model, vectorizer, selector, train_df)
    train_preds = label_encoder.inverse_transform(train_preds)
    train_score = metrics(train_preds, train_df['Label'])

    test_preds = model_testing(model, vectorizer, selector, test_df)
    test_preds = label_encoder.inverse_transform(test_preds)
    test_score = metrics(test_preds, test_df['Label'])

    print(f'Train Metric: {train_score:.6f}')
    print(f'Test Metric : {test_score:.6f}')
    print(f'Gap         : {train_score - test_score:.6f}')

    save_model(model)
    save_vectorizer(vectorizer)
    save_selector(selector)
    save_label_encoder(label_encoder)


if __name__ == '__main__':
    main()