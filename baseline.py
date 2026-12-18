import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from dataset import MODELS, load


def partition():
    texts, labels, names = load("train")
    train, val = train_test_split(
        range(len(texts)), test_size=0.1, random_state=42, stratify=labels
    )
    return texts, labels, names, train, val


if __name__ == "__main__":
    texts, labels, names, train, val = partition()
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, strip_accents="unicode"),
        LogisticRegression(C=8, solver="saga", max_iter=250, random_state=42),
    )
    model.fit([texts[i] for i in train], labels[train])
    pred = model.predict([texts[i] for i in val])
    print("Validation macro F1", f1_score(labels[val], pred, average="macro"))
    MODELS.mkdir(exist_ok=True)
    joblib.dump((model, names), MODELS / "baseline.joblib", compress=3)
