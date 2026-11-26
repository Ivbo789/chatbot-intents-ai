import csv
import re
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion

DATA_PATH = Path(__file__).parent / "data.csv"
THRESHOLD = 0.25

STOP_WORDS = {
    "се", "ти", "ли", "е", "ми", "ме", "да", "на", "за", "от", "с", "в", "и",
    "is", "it", "a", "an", "the", "to", "of", "in", "on", "for", "me", "my",
}


def preprocess_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-zа-я0-9\s]", " ", text)
    tokens = [w for w in text.split() if w not in STOP_WORDS]
    return " ".join(tokens)


def load_data():
    texts, intents = [], []
    with open(DATA_PATH, "r", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            texts.append(row["text"])
            intents.append(row["intent"])
    return texts, intents


def main():
    raw_texts, intents = load_data()
    clean_texts = [preprocess_text(t) for t in raw_texts]

    X_train, X_test, y_train, y_test, raw_train, raw_test = train_test_split(
        clean_texts, intents, raw_texts,
        test_size=0.20,
        random_state=42,
        stratify=intents,
    )

    vectorizer = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
    ])
    train_matrix = vectorizer.fit_transform(X_train)

    y_pred = []
    mistakes = []

    for clean_q, raw_q, true_label in zip(X_test, raw_test, y_test):
        q_vec = vectorizer.transform([clean_q])
        sims = cosine_similarity(q_vec, train_matrix)[0]
        best_idx = int(np.argmax(sims))
        best_score = float(sims[best_idx])
        pred_label = y_train[best_idx] if best_score >= THRESHOLD else "unknown"

        y_pred.append(pred_label)
        if pred_label != true_label:
            mistakes.append((raw_q, true_label, pred_label, best_score, raw_train[best_idx]))

    acc = accuracy_score(y_test, y_pred)
    print(f"Total examples: {len(raw_texts)} | Train: {len(X_train)} | Test: {len(X_test)}")
    print(f"Confidence threshold: {THRESHOLD}")
    print(f"Test Accuracy: {acc * 100:.2f}%\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    print(f"Misclassified / Unknown on Test Set ({len(mistakes)}):")
    for raw_q, true_l, pred_l, sc, matched in mistakes:
        print(f"  - '{raw_q}' | True: {true_l} -> Pred: {pred_l} (score={sc:.3f}, closest='{matched}')")

    print("\nEdge Case Tests (Out-of-scope / Typos / Synonyms):")
    edge_cases = [
        "are you gay",
        "Здравеи",
        "Колко струва един лаптоп?",
        "zdrasti kak si",
        "Can you tell me something hilarious?",
    ]
    for q in edge_cases:
        q_vec = vectorizer.transform([preprocess_text(q)])
        sims = cosine_similarity(q_vec, train_matrix)[0]
        best_idx = int(np.argmax(sims))
        best_score = float(sims[best_idx])
        pred_l = y_train[best_idx] if best_score >= THRESHOLD else "unknown"
        print(f"  - '{q}' -> {pred_l} (score={best_score:.3f}, closest='{raw_train[best_idx]}')")


if __name__ == "__main__":
    main()