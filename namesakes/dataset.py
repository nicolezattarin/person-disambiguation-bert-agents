"""Step 2. Turn the biographies into a filing task.

For every shared name we take several people, and several short snippets about each
of them. A method sees the shuffled snippets of one name and has to put them into one
folder per person. Names never cross between the train, dev and test splits.
"""
import argparse
import collections
import gzip
import json
import random
import re
from pathlib import Path

LIFESPAN = re.compile(r"\s*\([^()]*\b\d{4}\b[^()]*\)")
END = re.compile(r"\n(?:See also|Notes|References|Further reading|External links|Sources|Bibliography|Citations|Footnotes|Attribution|Category:.*)\b.*", re.S)
MIN_WORDS, MAX_WORDS = 40, 90


def clean(text):
    text = END.sub("", text)
    first, _, rest = text.partition(". ")
    return LIFESPAN.sub("", first, count=1) + ". " + rest


def snippets(text):
    """Cut running text into chunks of whole sentences, never across two sections."""
    chunks = []
    for paragraph in clean(text).split("\n"):
        if len(paragraph.split()) < 12:
            continue
        current = []
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])", paragraph.strip()):
            if current and len((" ".join(current + [sentence])).split()) > MAX_WORDS:
                chunks.append(" ".join(current))
                current = []
            current.append(sentence)
        chunks.append(" ".join(current))
    return [c for c in chunks if MIN_WORDS <= len(c.split()) <= MAX_WORDS]


def build(folder, seed=7, n_dev=20, n_test=40, n_train=3000):
    rng = random.Random(seed)
    people = collections.defaultdict(list)
    for path in sorted(folder.glob("*.jsonl.gz")):
        with gzip.open(path, "rt") as f:
            for line in f:
                bio = json.loads(line)
                people[bio["name"]].append(bio)

    names = {}
    for name in sorted(people):
        usable = []
        for bio in people[name]:
            # The surname must appear, so that every snippet is really about the person.
            parts = [s for s in snippets(bio["text"]) if name.split()[-1] in s]
            if len(parts) >= 2:
                usable.append((bio["title"], parts))
        if len(usable) >= 2:
            names[name] = usable

    crowded = [n for n in names if len(names[n]) >= 3]
    rng.shuffle(crowded)
    held_out = crowded[:n_dev + n_test]
    rest = [n for n in names if n not in set(held_out)]
    rng.shuffle(rest)

    def case(name):
        chosen = rng.sample(names[name], min(len(names[name]), rng.randint(3, 5)))
        items = []
        for title, parts in chosen:
            for text in rng.sample(parts, min(len(parts), rng.randint(2, 4))):
                items.append({"person": title, "text": text})
        rng.shuffle(items)
        return {"name": name, "snippets": items}

    return {
        "dev": [case(n) for n in held_out[:n_dev]],
        "test": [case(n) for n in held_out[n_dev:]],
        "train": [case(n) for n in rest[:n_train]],
    }


def load(split, folder=Path("data")):
    with open(folder / f"{split}.jsonl") as f:
        return [json.loads(line) for line in f]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--biographies", type=Path, default=Path("data/biographies"))
    p.add_argument("--out", type=Path, default=Path("data"))
    a = p.parse_args()
    for split, cases in build(a.biographies).items():
        with open(a.out / f"{split}.jsonl", "w") as f:
            for c in cases:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        print(split, len(cases), "names,", sum(len({s["person"] for s in c["snippets"]}) for c in cases),
              "people,", sum(len(c["snippets"]) for c in cases), "snippets")
