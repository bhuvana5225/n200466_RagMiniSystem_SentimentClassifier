import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score


def main() -> None:
    train = pd.read_csv('data/sentiment/train.csv')
    dev = pd.read_csv('data/sentiment/dev.csv')

    # Map labels {-1,1} -> {0,1} if needed
    for df in (train, dev):
        unique_vals = set(pd.unique(df['label']))
        if unique_vals <= {-1, 1}:
            df['label'] = (df['label'].astype(int) == 1).astype(int)

    Xtr = train['text'].fillna('').str.lower()
    Xdv = dev['text'].fillna('').str.lower()
    ytr = train['label'].astype(int).values
    ydv = dev['label'].astype(int).values

    vec = TfidfVectorizer(ngram_range=(1, 1), strip_accents='unicode')
    Xtrv = vec.fit_transform(Xtr)
    Xdvv = vec.transform(Xdv)

    clf = LogisticRegression(max_iter=200)
    clf.fit(Xtrv, ytr)

    pred = clf.predict(Xdvv)
    acc = accuracy_score(ydv, pred)
    f1b = f1_score(ydv, pred, average='binary')
    print(f"Baseline dev accuracy: {acc:.4f}")
    print(f"Baseline dev F1 (binary): {f1b:.4f}")


if __name__ == '__main__':
    main()


