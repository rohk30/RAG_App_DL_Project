import json, os, pickle
from typing import List, Dict
from sklearn.feature_extraction.text import TfidfVectorizer

def build_index(data_path="data/knowledge_base.json", out_path="rag/index.pkl"):
    with open(data_path, "r", encoding="utf-8") as f:
        docs: List[Dict] = json.load(f)

    corpus = [d["title"] + " | " + d["text"] for d in docs]
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1,2))
    X = vec.fit_transform(corpus)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump({"docs": docs, "vectorizer": vec, "X": X}, f)

if __name__ == "__main__":
    build_index()
    print("Index built -> rag/index.pkl")
