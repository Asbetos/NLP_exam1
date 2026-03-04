# ------------------------Libraries------------------------------------
import pandas as pd
import re
import html
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import cohen_kappa_score, f1_score
from sklearn.preprocessing import LabelEncoder
import pickle
from joblib import dump

nickname = 'Dora'  # change if your nickname is different


# ----------------------------------------------------------------------

def clean_text(text):
    """Critical preprocessing for this dataset (removes HTML tags, unescapes entities, normalizes whitespace)"""
    if not isinstance(text, str):
        text = str(text)
    # Unescape HTML entities first (&lt; -> <, &#39; -> ', etc.)
    text = html.unescape(text)
    # Remove HTML tags
    text = re.sub(r'<[^>]+>', ' ', text)
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()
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
    # Apply cleaning (this will be baked into the saved vectorizer indirectly via apply before fit)
    train_df["Text"] = train_df["Text"].apply(clean_text)

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 3),  # trigrams give a nice boost on news text
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
        stop_words='english',
        max_features=60000,
        strip_accents='unicode'
    )

    X_train = vectorizer.fit_transform(train_df["Text"])

    label_encoder.fit(train_df["Label"])
    y_train = label_encoder.transform(train_df["Label"])

    # Stronger model than baseline MultinomialNB
    model = LinearSVC(
        C=0.5,
        dual=False,
        max_iter=2000,
        random_state=42
    )

    model.fit(X_train, y_train)

    return model, vectorizer


def model_testing(model, vectorizer, test_df):
    test_df = test_df.copy()
    test_df["Text"] = test_df["Text"].apply(clean_text)

    X_test = vectorizer.transform(test_df["Text"])
    predictions = model.predict(X_test)
    return predictions


def metrics(predictions, test_df):
    kappa = cohen_kappa_score(
        test_df['Label'],
        predictions,
        weights='quadratic'  # REQUIRED
    )
    f1 = f1_score(
        test_df['Label'],
        predictions,
        average='macro'
    )
    return 0.5 * kappa + 0.5 * f1


def save_model(model):
    with open(f'{nickname}_model.pickle', 'wb') as f:
        pickle.dump(model, f)


def save_vectorizer(vectorizer):
    dump(vectorizer, f'{nickname}_vectorizer.joblib')


def save_label_encoder(label_encoder):
    dump(label_encoder, f'{nickname}_labelencoder.joblib')


# ----------------------------------------------------------------------

def main():
    df = read_data(path="../Data/train.xlsx")

    train_df, test_df = split(df, split='test')

    label_encoder = LabelEncoder()

    model, vectorizer = model_training(train_df, label_encoder)

    predictions = model_testing(model, vectorizer, test_df)

    predictions = label_encoder.inverse_transform(predictions)

    metric_score = metrics(predictions, test_df)

    print(f'Improved Metric score: {metric_score}')

    save_model(model)
    save_vectorizer(vectorizer)
    save_label_encoder(label_encoder)


if __name__ == '__main__':
    main()