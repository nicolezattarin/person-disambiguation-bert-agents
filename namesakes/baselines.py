"""Methods that score pairs of snippets and then group them.

`lstm` and `bert` are the two ideas of the 2023 version of this repository, rebuilt on
the new data: the shared name is replaced by [MASK] and the model is trained on pairs
labelled "same person" or "different person". `tfidf` and `embedding` need no training.
"""
import itertools
import random

import numpy as np
from sklearn.cluster import AgglomerativeClustering

MASK = "[MASK]"


def mask_name(text, name):
    for part in sorted(set(name.split()), key=len, reverse=True):
        text = text.replace(part, MASK)
    return text.replace(f"{MASK} {MASK}", MASK)


def group(similarity, threshold):
    """Average-link clustering: join folders while their mean similarity beats the threshold."""
    if len(similarity) == 1:
        return [0]
    model = AgglomerativeClustering(n_clusters=None, metric="precomputed", linkage="average",
                                    distance_threshold=1 - threshold)
    return model.fit_predict(1 - np.asarray(similarity)).tolist()


def best_threshold(cases, similarities, score):
    """Pick the threshold on the dev names only."""
    values = np.concatenate([np.asarray(s)[np.triu_indices(len(s), 1)] for s in similarities])
    grid = np.unique(np.quantile(values, np.linspace(0, 1, 101)))
    return max(grid, key=lambda t: score(cases, [group(s, t) for s in similarities])["f1"])


def tfidf(cases, train):
    from sklearn.feature_extraction.text import TfidfVectorizer
    vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True)
    vectorizer.fit(s["text"] for c in train for s in c["snippets"])
    out = []
    for c in cases:
        x = vectorizer.transform(mask_name(s["text"], c["name"]) for s in c["snippets"])
        out.append((x @ x.T).toarray())
    return out


def embedding(cases, model_path):
    from llama_cpp import Llama
    model = Llama(model_path, embedding=True, n_ctx=2048, verbose=False)
    out = []
    for c in cases:
        x = np.array([model.embed("task: clustering | query: " + s["text"]) for s in c["snippets"]])
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        out.append(x @ x.T)
    return out


def training_pairs(train, limit, seed=0):
    """Balanced pairs. Both sides always carry the same name, so negatives are true namesakes."""
    rng = random.Random(seed)
    same, different = [], []
    for c in train:
        for a, b in itertools.combinations(c["snippets"], 2):
            pair = (mask_name(a["text"], c["name"]), mask_name(b["text"], c["name"]))
            (same if a["person"] == b["person"] else different).append(pair)
    n = min(limit // 2, len(same), len(different))
    pairs = [(a, b, 1) for a, b in rng.sample(same, n)] + [(a, b, 0) for a, b in rng.sample(different, n)]
    rng.shuffle(pairs)
    return pairs


def pair_matrix(cases, probability):
    """Fill one symmetric matrix per name from a function that scores a list of text pairs."""
    out = []
    for c in cases:
        texts = [mask_name(s["text"], c["name"]) for s in c["snippets"]]
        index = list(itertools.combinations(range(len(texts)), 2))
        m = np.eye(len(texts))
        both_ways = [(texts[i], texts[j]) for i, j in index] + [(texts[j], texts[i]) for i, j in index]
        p = np.asarray(probability(both_ways)).reshape(2, -1).mean(0)
        for (i, j), value in zip(index, p):
            m[i, j] = m[j, i] = value
        out.append(m)
    return out
