"""Step 3. Run every method on the same names and save its folders to results/.

    python run.py --methods tfidf embedding           seconds
    python run.py --methods lstm bert                 trains on CPU, about 70 minutes
    python run.py --methods single_prompt agent       local language model, about 50 minutes

Thresholds are chosen on the dev names. The test names are only used for the final score.
"""
import argparse
import json
import time
from pathlib import Path

from namesakes import agent, baselines, dataset, metrics

SPLIT_BELOW, MERGE_ABOVE = 0.76, 0.72  # set by looking at the dev names, see README


def by_threshold(similarities, cases):
    threshold = baselines.best_threshold(cases["dev"], similarities["dev"], metrics.summary)
    return float(threshold), {s: [baselines.group(m, threshold) for m in similarities[s]] for s in cases}


def neural(kind, cases, train, args):
    import torch
    from namesakes import neural as nets
    torch.manual_seed(0)
    tokenizer = nets.load_tokenizer(args.bert)
    if kind == "lstm":
        pairs = baselines.training_pairs(train, args.lstm_pairs)
        model = nets.train(nets.SiameseLSTM(len(tokenizer)), tokenizer, pairs, epochs=4, batch_size=64, rate=1e-3)
    else:
        pairs = baselines.training_pairs(train, args.bert_pairs)
        model = nets.train(nets.MaskBert(args.bert), tokenizer, pairs, epochs=1, batch_size=16, rate=3e-5)
    score = nets.scorer(model, tokenizer)
    return {s: baselines.pair_matrix(cases[s], score) for s in cases}


def save(method, split, cases, folders, **extra):
    result = metrics.summary(cases, folders)
    low, high = metrics.interval(result["f1_per_name"])
    Path("results").mkdir(exist_ok=True)
    with open(f"results/{method}.{split}.json", "w") as f:
        json.dump({"method": method, "split": split, **result, "f1_interval": [low, high], **extra,
                   "folders": folders}, f, indent=1)
    print(f"{method:14s} {split:5s} F1 {result['f1']:.3f} [{low:.2f}, {high:.2f}]  P {result['precision']:.3f}  "
          f"R {result['recall']:.3f}  perfect {result['perfect']}/{result['names']}", flush=True)


def main(args):
    cases = {s: dataset.load(s) for s in args.splits}
    if "dev" not in cases and set(args.methods) - {"single_prompt", "agent", "one_folder", "all_separate"}:
        cases = {"dev": dataset.load("dev"), **cases}

    for method in args.methods:
        start = time.time()
        if method == "one_folder":
            for s, c in cases.items():
                save(method, s, c, [[0] * len(x["snippets"]) for x in c])
        elif method == "all_separate":
            for s, c in cases.items():
                save(method, s, c, [list(range(len(x["snippets"]))) for x in c])
        elif method in ("tfidf", "embedding", "lstm", "bert"):
            train = dataset.load("train") if method != "embedding" else None
            if method == "tfidf":
                sims = {s: baselines.tfidf(c, train) for s, c in cases.items()}
            elif method == "embedding":
                sims = {s: baselines.embedding(c, args.embedding_model) for s, c in cases.items()}
            else:
                sims = neural(method, cases, train, args)
            threshold, folders = by_threshold(sims, cases)
            for s in cases:
                save(method, s, cases[s], folders[s], threshold=threshold, seconds=round(time.time() - start))
        else:
            for s, c in cases.items():
                language_model(method, s, c, args)


def language_model(method, split, cases, args):
    model = agent.LocalModel(args.language_model, args.threads)
    if method == "agent":  # the agent starts from the single-prompt folders, so run that method first
        with open(f"results/single_prompt.{split}.json") as f:
            draft = json.load(f)
        sims = baselines.embedding(cases, args.embedding_model)
    start, folders, logs = time.time(), [], []
    for i, case in enumerate(cases):
        if method == "agent":
            out, log = agent.run_agent(model, case, sims[i], draft["folders"][i], SPLIT_BELOW, MERGE_ABOVE)
        else:
            out, log = agent.run_single_prompt(model, case)
        folders.append(out)
        logs.append(log)
        truth = [x["person"] for x in case["snippets"]]
        print(f"  {case['name']}: F1 {metrics.b_cubed(truth, out)[2]:.2f}, "
              f"{model.calls} calls, {time.time() - start:.0f}s", flush=True)
    cost = {"calls": model.calls, "tokens": model.tokens, "seconds": round(time.time() - start)}
    if method == "agent":  # the draft is part of the bill
        cost = {k: v + draft[k] for k, v in cost.items()}
    save(method, split, cases, folders, **cost, log=logs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--methods", nargs="+", default=["one_folder", "all_separate", "tfidf", "embedding"])
    p.add_argument("--splits", nargs="+", default=["dev", "test"])
    p.add_argument("--embedding-model", default="models/embeddinggemma.gguf")
    p.add_argument("--language-model", default="models/qwen3-4b-instruct.gguf")
    p.add_argument("--bert", default="models/bert-base-cased")
    p.add_argument("--lstm-pairs", type=int, default=36000)
    p.add_argument("--bert-pairs", type=int, default=6000)
    p.add_argument("--threads", type=int)
    main(p.parse_args())
