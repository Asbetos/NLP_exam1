# ------------------------Libraries------------------------------------
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import cohen_kappa_score, f1_score
from sklearn.preprocessing import LabelEncoder
import pickle
from joblib import dump

nickname = 'Dora'  # students will replace this
# ----------------------------------------------------------------------


def read_data(path):
    df = pd.read_excel(path)
    return df


def split(df, split='test'):
    train_df = df[df['split'] == 'train']
    test_df = df[df['split'] == split]
    return train_df, test_df


def model_training(train_df, label_encoder):
    train_df = train_df.copy()
    train_df["Text"] = train_df["Text"].astype(str)

    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    X_train = vectorizer.fit_transform(train_df["Text"])

    model = MultinomialNB(alpha=0.1)

    train_df["Label_enc"] = label_encoder.fit_transform(train_df["Label"])
    model.fit(X_train, train_df["Label_enc"])

    return model, vectorizer


def model_testing(model, vectorizer, test_df):
    test_df = test_df.copy()
    test_df["Text"] = test_df["Text"].astype(str)

    X_test = vectorizer.transform(test_df["Text"])
    predictions = model.predict(X_test)

    return predictions


def metrics(predictions, test_df):
    kappa = cohen_kappa_score(
        test_df['Label'],
        predictions,
        weights='quadratic'   # REQUIRED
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

    print(f'Metric score: {metric_score}')

    save_model(model)
    save_vectorizer(vectorizer)
    save_label_encoder(label_encoder)


if __name__ == '__main__':
    main()