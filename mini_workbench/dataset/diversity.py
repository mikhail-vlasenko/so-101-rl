"""Audit lexical and structural diversity independently of encoder scores.

The normalized template proxy replaces frequent object, side and container
names. This deliberately misses many paraphrases. Measure residual overlap
using token trigrams and maximum trigram Jaccard to a training sentence.
"""

from collections import Counter
from statistics import mean

from mini_workbench.followup.bank import SIZES, prompts
from mini_workbench.transfer.runs import write

from .data import OUT, Neighbors, dataset, normalize, skeleton, trigrams


def compare(reference, queries):
    index = Neighbors(reference)
    return [index.similarity(text) for text in queries if trigrams(text)]


def summarize(rows):
    training = [r.text for r in rows if r.split == "train"]
    test = [r.text for r in rows if r.split == "test"]
    legacy = prompts()
    for name, strings in (
        ("old_train", legacy[:, : SIZES[-1]].ravel()),
        ("old_test", legacy[:, SIZES[-1] :].ravel()),
        ("train", training),
        ("dev", [r.text for r in rows if r.split == "dev"]),
        ("test", test),
    ):
        tokens = [normalize(t).split() for t in strings]
        words = {w for line in tokens for w in line}
        templates = Counter(map(skeleton, strings))
        yield {
            "split": name,
            "sentences": len(strings),
            "words": len(words),
            "mean_tokens": round(mean(map(len, tokens)), 2),
            "patterns": len(templates),
            "most_common": max(templates.values()),
            "trigrams": len(set().union(*map(trigrams, strings))),
        }


if __name__ == "__main__":
    rows = dataset()
    write(OUT / "diversity.csv", list(summarize(rows)))
    training = [r.text for r in rows if r.split == "train"]
    queries = [r.text for r in rows if r.split == "test"]
    overlap = compare(training, queries)
    print(
        "Test commands with trigrams, mean nearest similarity, >=0.8",
        len(overlap),
        mean(overlap),
        sum(s >= 0.8 for s in overlap),
    )
