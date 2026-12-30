"""The filing agent: draft, look for doubt, ask, act.

  drafter       a language model sees all texts of one name at once and proposes the folders
  doubt finder  compares texts by embedding and points at what looks wrong in the draft:
                a folder whose two halves are not alike, or two folders that are very alike
  investigator  the same language model reads just those texts, writes down its reasoning and
                says whether they are about the same person
  loop          acts on the verdict, then looks for the next doubt, and stops when none is left

A folder is split only if the doubt finder and the investigator agree. On the dev names the
model is almost always right when it says "same", but often wrong when it says "different".
"""
import re

import numpy as np
from sklearn.cluster import AgglomerativeClustering

INVESTIGATOR = """Several different people in history are called {name}. You get two folders of texts. All texts inside one folder are about one person called {name}. Decide whether folder A and folder B could be about the same person.

Work like this:
- Look for a contradiction first: dates that cannot fit in one lifetime, or lives in different countries, or careers that cannot belong together. A contradiction means DIFFERENT.
- If there is no contradiction, look for a link: the same field of work, period, region, employer or relative. A link means SAME, even if the texts tell different episodes of the life.
- A detail that one folder simply does not mention is not a contradiction.
- If there is neither, answer DIFFERENT.

Reply in exactly this form:
Reason: <one sentence of at most 25 words with the decisive details>
Verdict: SAME or DIFFERENT"""

SINGLE = """Several different people in history are called {name}. Below are numbered texts, each about one of them. Group the texts so that each group is about one person.

Work like this:
- Look for contradictions: dates that cannot fit in one lifetime, or lives in different countries, or careers that cannot belong together. Such texts belong to different people.
- Look for links: the same field of work, period, region, employer or relative. Such texts belong to the same person, even if they tell different episodes of the life.
- A detail that one text simply does not mention is not a contradiction.

Every text number must appear exactly once. Reply with one line per person and nothing else, in this form:
<who the person is, in a few words>: <text numbers separated by commas>"""


class LocalModel:
    """A GGUF model run by llama.cpp, with no key and no network. Temperature is 0, so runs repeat."""

    def __init__(self, path, threads=None):
        from llama_cpp import Llama
        self.llm = Llama(path, n_ctx=8192, n_threads=threads, verbose=False, seed=0)
        self.calls = self.tokens = 0

    def ask(self, system, user, max_tokens):
        reply = self.llm.create_chat_completion(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0, max_tokens=max_tokens)
        self.calls += 1
        self.tokens += reply["usage"]["total_tokens"]
        return reply["choices"][0]["message"]["content"].strip()


def folder_text(label, members, texts, limit=3):
    return f"Folder {label}\n" + "\n".join(f"- {texts[m]}" for m in members[:limit])


def investigate(model, name, first, second, texts):
    reply = model.ask(INVESTIGATOR.format(name=name),
                      f"{folder_text('A', first, texts)}\n\n{folder_text('B', second, texts)}", max_tokens=120)
    verdict = re.search(r"Verdict:\W*(SAME|DIFFERENT)", reply, re.I)
    reason = re.search(r"Reason:\s*(.+)", reply)
    return bool(verdict and verdict[1].upper() == "SAME"), reason[1] if reason else reply


def halves(members, similarity):
    """The most natural way to cut a folder in two, by average-link clustering."""
    sub = np.asarray(similarity)[np.ix_(members, members)]
    side = AgglomerativeClustering(n_clusters=2, metric="precomputed", linkage="average").fit_predict(1 - sub)
    return [m for m, k in zip(members, side) if k == 0], [m for m, k in zip(members, side) if k == 1]


def run_agent(model, case, similarity, draft, split_below, merge_above):
    """Correct a draft. Returns the final folders and every question asked on the way."""
    similarity = np.asarray(similarity)
    texts = [s["text"] for s in case["snippets"]]
    different, log = set(), []

    def ask(kind, a, b):
        closeness = float(similarity[np.ix_(a, b)].mean())
        same, reason = investigate(model, case["name"], a, b, texts)
        log.append({"doubt": kind, "a": a, "b": b, "similarity": round(closeness, 3), "same": same, "reason": reason})
        if not same:
            different.add(frozenset((tuple(a), tuple(b))))
        return same

    # Doubt 1: does one folder hold two people?
    folders, queue = [], [[i for i, k in enumerate(draft) if k == g] for g in dict.fromkeys(draft)]
    while queue:
        members = queue.pop(0)
        if len(members) > 1:
            a, b = halves(members, similarity)
            if similarity[np.ix_(a, b)].mean() < split_below and not ask("split?", a, b):
                queue += [a, b]
                continue
        folders.append(members)

    # Doubt 2: do two folders hold the same person? Start with the most similar pair.
    while True:
        pairs = [(float(similarity[np.ix_(a, b)].mean()), x, y)
                 for x, a in enumerate(folders) for y, b in enumerate(folders)
                 if x < y and frozenset((tuple(a), tuple(b))) not in different]
        score, x, y = max(pairs, default=(-1, 0, 0))
        if score < merge_above:
            break
        if ask("merge?", folders[x], folders[y]):
            folders[x] = sorted(folders[x] + folders[y])
            del folders[y]

    out = [None] * len(texts)
    for k, members in enumerate(folders):
        for m in members:
            out[m] = k
    return out, log


def run_single_prompt(model, case):
    """Show the model everything at once. This is the agent's draft, and a method of its own."""
    n = len(case["snippets"])
    texts = "\n\n".join(f"Text {i}: {s['text']}" for i, s in enumerate(case["snippets"], 1))
    reply = model.ask(SINGLE.format(name=case["name"]), texts, max_tokens=400)
    out = [None] * n
    for group, line in enumerate(reply.splitlines()):
        for number in re.findall(r"\d+", line.rpartition(":")[2]):
            if 1 <= int(number) <= n and out[int(number) - 1] is None:
                out[int(number) - 1] = group
    # A text the model forgot gets a folder of its own.
    return [v if v is not None else 1000 + i for i, v in enumerate(out)], reply
