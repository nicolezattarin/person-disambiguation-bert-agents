"""Scores for one name: how well do the predicted folders match the real people?"""
import random


def b_cubed(truth, folders):
    """Precision falls when a folder mixes people, recall when a person is split over folders."""
    n = len(truth)
    precision = recall = 0.0
    for i in range(n):
        same_folder = {j for j in range(n) if folders[j] == folders[i]}
        same_person = {j for j in range(n) if truth[j] == truth[i]}
        both = len(same_folder & same_person)
        precision += both / len(same_folder) / n
        recall += both / len(same_person) / n
    return precision, recall, 2 * precision * recall / (precision + recall)


def is_perfect(truth, folders):
    return len(set(zip(truth, folders))) == len(set(truth)) == len(set(folders))


def summary(cases, predictions):
    """Average over names, so that a crowded name counts as much as a small one."""
    rows = [b_cubed([s["person"] for s in c["snippets"]], p) for c, p in zip(cases, predictions, strict=True)]
    perfect = [is_perfect([s["person"] for s in c["snippets"]], p) for c, p in zip(cases, predictions)]
    n = len(rows)
    return {
        "precision": sum(r[0] for r in rows) / n,
        "recall": sum(r[1] for r in rows) / n,
        "f1": sum(r[2] for r in rows) / n,
        "perfect": sum(perfect),
        "names": n,
        "f1_per_name": [r[2] for r in rows],
    }


def interval(values, seed=0, rounds=5000):
    """95% bootstrap interval of the mean, resampling names."""
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(rounds))
    return means[int(0.025 * rounds)], means[int(0.975 * rounds)]
