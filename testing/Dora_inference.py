import argparse
import os
import re
import pickle

import numpy as np
import pandas as pd
import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
from scipy.sparse import hstack, csr_matrix
from sklearn.metrics import cohen_kappa_score, f1_score
from joblib import load

for resource in ['wordnet', 'omw-1.4', 'stopwords']:
    try:
        nltk.data.find(f'corpora/{resource}')
    except LookupError:
        nltk.download(resource, quiet=True)

nickname = 'Dora'

lemmatizer = WordNetLemmatizer()
STOP_WORDS = set(stopwords.words('english'))
NEGATION_WORDS = {
    'no', 'not', 'nor', 'neither', 'never', 'nobody',
    'nothing', 'nowhere', "don't", "doesn't", "didn't",
    "won't", "wouldn't", "couldn't", "shouldn't", "isn't",
    "aren't", "wasn't", "weren't", "haven't", "hasn't",
    "hadn't", "can't", "cannot",
}
STOP_WORDS -= NEGATION_WORDS


def preprocess_text(text: str) -> str:
    if pd.isna(text) or not isinstance(text, str):
        return ""
    text = re.sub(r"<[^>]+>", " ", text)
    text = str(text).strip().lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"n't", " not", text)
    text = re.sub(r"'re", " are", text)
    text = re.sub(r"'s", " is", text)
    text = re.sub(r"'d", " would", text)
    text = re.sub(r"'ll", " will", text)
    text = re.sub(r"'ve", " have", text)
    text = re.sub(r"'m", " am", text)
    text = re.sub(r"\d+", " NUM ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = text.split()
    tokens = [
        lemmatizer.lemmatize(w)
        for w in tokens
        if w not in STOP_WORDS and len(w) > 1
    ]
    return " ".join(tokens)


def read_data(path):
    return pd.read_excel(path)


def split_data(df, split='test'):
    return df[df['split'] == split].copy()


def load_model(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


def load_vectorizer(path):
    return load(path)


def load_labelencoder(path):
    return load(path)


def inference(test_df, vectorizers, label_encoder, model_path):
    test_df = test_df.copy()
    test_df['Text'] = test_df['Text'].astype(str)
    test_df['processed_text'] = test_df['Text'].apply(preprocess_text)

    vec_word = vectorizers['word']
    vec_char = vectorizers['char']

    X_word = vec_word.transform(test_df['processed_text'])
    X_char = vec_char.transform(test_df['processed_text'])

    # Hand-crafted features (same as training)
    raw_texts = test_df['Text'].astype(str)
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
    nmin = numeric_feats.min(axis=0, keepdims=True)
    nmax = numeric_feats.max(axis=0, keepdims=True)
    numeric_feats = (numeric_feats - nmin) / (nmax - nmin + 1e-8)

    X = hstack([X_word, X_char, csr_matrix(numeric_feats)])

    model = load_model(model_path)
    predictions = model.predict(X)
    predictions = label_encoder.inverse_transform(predictions)
    return predictions


def metrics(predictions, test_df):
    kappa = cohen_kappa_score(test_df['Label'], predictions, weights='quadratic')
    f1 = f1_score(test_df['Label'], predictions, average='macro')
    return 0.5 * kappa + 0.5 * f1


def main(data_path, train_file, model_path, split):
    df = read_data(os.path.join(data_path, train_file))
    test_df = split_data(df, split)

    label_encoder = load_labelencoder(
        os.path.join(model_path, f'{nickname}_labelencoder.joblib')
    )
    vectorizers = load_vectorizer(
        os.path.join(model_path, f'{nickname}_vectorizer.joblib')
    )

    predictions = inference(
        test_df, vectorizers, label_encoder,
        os.path.join(model_path, f'{nickname}_model.pickle')
    )

    np.save(
        os.path.join(model_path, f'{nickname}-{split}_predictions.npy'),
        predictions,
    )

    score = metrics(predictions, test_df)
    print(f'Metric score: {score}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', type=str)
    parser.add_argument('--train_df', type=str)
    parser.add_argument('--model_path', type=str)
    parser.add_argument('--split', type=str)
    args = parser.parse_args()
    main(args.data_path, args.train_df, args.model_path, args.split)