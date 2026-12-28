"""Build the speaker corpus from the compact, original author transcripts.

Each row gives two labels via the group code, flags for each utterance and
two English strings. Only the first nine rows in A-I are authored twins.
Keep a surviving singleton when its twin is quarantined, clearing the link.
The richer action labels describe the intended plan, including hypothetical
steps after clarification. A missing side never means free choice.
"""

import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from mini_workbench.followup import bank
from mini_workbench.transfer.commands import OMISSIONS
from mini_workbench.transfer.runs import write

SOURCE = Path(__file__).with_name("corpus")
CACHE = Path("outputs/dataset")
OUT = Path("research/language_dataset")
NAMES = bank.NAMES[:10] + (
    "retrieve_sponge",
    "retrieve_brick",
    "sponge_beside_brick",
    "brick_beside_sponge",
    "clarify_sponge",
    "clarify_brick",
    "touch_sponge_brick",
    "touch_brick_sponge",
)
TASKS = tuple(range(len(NAMES)))
CANON = tuple(bank.prompts()[:10, 0].tolist()) + (
    "Open the drawer and take out the sponge. Hold it up.",
    "Open the drawer and take out the brick. Hold it up.",
    "Put the sponge beside the brick.",
    "Put the brick beside the sponge.",
    "Put the sponge in a tray. The side is unspecified.",
    "Put the brick in a tray. The side is unspecified.",
    "Touch the sponge and then touch the brick.",
    "Touch the brick and then touch the sponge.",
)
GROUPS = {g: (i * 2, i * 2 + 1) for i, g in enumerate("ABCDEFGHI")}
GROUPS.update(J=(0, 6), K=(1, 7))
FLAGS = "inctvm"
# Nine task families x two objects. The object is the mover or held item,
# except for double touches where it denotes the first contact.
FAMILY = (0, 0, 1, 2, 1, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8)
ITEM = (0, 1, 0, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1)
ACTIONS = {
    "grasp": (0, 1, 2, 4, 5, 6, 7),
    "release": (1, 2, 6, 7),
    "sustain": (0, 4, 5),
    "first_touch": (3, 4, 8),
    "open_drawer": (5,),
    "relative": (6,),
    "clarify": (7,),
    "ordered": (4, 5, 8),
    "keep_open": (3, 8),
}
# Excluded before fitting all new readers, including during model selection.
OBJECT_WORDS = r"scrubbers?|cuboids?|scourers?|parallelepipeds?"
OBJECT_ALIAS = re.compile(rf"\b(?:{OBJECT_WORDS})\b")
RESERVE = re.compile(rf"\b(?:{OBJECT_WORDS}|receptacles?|leftmost|rightmost|catchpans?)\b")
ALIASES = re.compile(
    r"\b(?:cleaning sponge|foam pad|sponge|foam|scrubber|scourer|yellow|blue|brick|building block|block|cuboid|parallelepiped)\b"
)
BINS = re.compile(r"\b(?:tray|bin|container|basket|receptacle|catchpan)\b")
SIDES = re.compile(r"\b(?:left|right)(?:most| hand)?\b")


def normalize(text):
    raw = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    return " ".join(re.findall("[a-z0-9]+", raw.replace("'", "")))


def skeleton(text):
    return SIDES.sub("direction", BINS.sub("destination", ALIASES.sub("object", normalize(text))))


def trigrams(text):
    tokens = normalize(text).split()
    return set(zip(tokens, tokens[1:], tokens[2:]))


class Neighbors:
    """Exact maximum token-trigram Jaccard via an inverted index."""

    def __init__(self, texts):
        self.lookup = defaultdict(list)
        self.sizes = []
        for i, text in enumerate(texts):
            grams = trigrams(text)
            self.sizes.append(len(grams))
            for gram in grams:
                self.lookup[gram].append(i)

    def similarity(self, text):
        grams = trigrams(text)
        shared = Counter(i for gram in grams for i in self.lookup[gram])
        return max((n / (self.sizes[i] + len(grams) - n) for i, n in shared.items()), default=0.0)


def role(i):
    return "train" if i <= 24 else "dev" if i <= 26 else "test"


@dataclass(frozen=True)
class Row:
    author: str
    task: int
    text: str
    flags: str
    twin: str
    split: str
    alias: bool

    @property
    def noun_alias(self):
        return bool(OBJECT_ALIAS.search(normalize(self.text)))

    def labels(self):
        return [int(FAMILY[self.task] in subset) for subset in ACTIONS.values()] + [
            int(flag in self.flags) for flag in FLAGS
        ]


def read_source(i):
    author = f"a{i:02d}"
    seed, persona, *lines = (SOURCE / f"{author}.txt").read_text().splitlines()
    if not re.fullmatch("[0-9a-f]{64}", seed) or not persona:
        raise ValueError(f"Invalid provenance for {author}")
    counts = Counter()
    rows = []
    for line in lines:
        group, one, two, first, second = (s.strip() for s in line.split("|"))
        counts[group] += 1
        twin = f"{author}-{group}{counts[group]}" if counts[group] <= 9 else ""
        for task, flags, text in zip(GROUPS[group], (one, two), (first, second), strict=True):
            flags = "" if flags == "-" else flags
            if not normalize(text) or set(flags) - set(FLAGS):
                raise ValueError(f"Invalid label in {author} {line}")
            rows.append(
                Row(author, task, text, flags, twin, role(i), bool(RESERVE.search(normalize(text))))
            )
    expected = {k: 18 for k in "ABCDEFGHI"}
    if i >= 4:
        expected.update(J=4, K=4)
    if counts != expected:
        raise ValueError(f"Unexpected group sizes {author} {counts}")
    return seed, persona, rows


def prune(candidates):
    # Test speakers take precedence over development, then training. Exclude
    # legacy prompts on both sides so the old reader has no exact advantage.
    legacy = bank.prompts().ravel()
    old = set(map(normalize, legacy)) | set(map(normalize, CANON))
    protected = set(map(skeleton, legacy))
    seen = set()
    kept = []
    reasons = Counter()
    for split in ("test", "dev", "train"):
        neighbors = Neighbors([*legacy, *(r.text for r in kept)])
        for r in candidates:
            if r.split != split:
                continue
            key = normalize(r.text)
            reason = ""
            # The lightest writer mirrored the second half too and
            # sometimes reversed the final instruction after a correction.
            if r.author == "a02" and not r.twin:
                reason = "review"
            elif split != "test" and r.alias:
                reason = "alias"
            elif key in old:
                reason = "legacy"
            elif key in seen:
                reason = "duplicate"
            elif skeleton(r.text) in protected:
                reason = "pattern"
            elif neighbors.similarity(r.text) >= 0.80:
                reason = "near"
            if reason:
                reasons[r.author, reason] += 1
            else:
                seen.add(key)
                kept.append(r)
        protected.update(skeleton(r.text) for r in kept)
    twins = Counter(r.twin for r in kept if r.twin)
    return [
        r
        if not r.twin or twins[r.twin] == 2
        else Row(r.author, r.task, r.text, r.flags, "", r.split, r.alias)
        for r in kept
    ], reasons


def dataset():
    return prune([r for i in range(1, 33) for r in read_source(i)[2]])[0]


def audit(rows):
    if len({normalize(r.text) for r in rows}) != len(rows):
        raise ValueError("Normalized duplicate")
    for attr in (lambda r: r.author, lambda r: skeleton(r.text)):
        seen = {}
        for r in rows:
            if seen.setdefault(attr(r), r.split) != r.split:
                raise ValueError("Speaker or pattern overlap")
    if any(RESERVE.search(normalize(r.text)) for r in rows if r.split != "test"):
        raise ValueError("Held vocabulary leaked")
    twins = {}
    for r in rows:
        if r.twin:
            twins.setdefault(r.twin, []).append(r)
    for a, b in twins.values():
        if a.task == b.task or a.split != b.split or a.author != b.author:
            raise ValueError("Bad minimal pair")
    if sum(r.split == "test" for r in rows) < 1000:
        raise ValueError("Short test bank")
    if min(sum(r.split == "train" and r.task != o for r in rows) for o in OMISSIONS) < 6000:
        raise ValueError("Short training fold")


def build():
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    sources = [read_source(i) for i in range(1, 33)]
    if len({seed for seed, _, _ in sources}) != 32:
        raise ValueError("Seed collision")
    rows, removed = prune([r for _, _, batch in sources for r in batch])
    audit(rows)
    manifests = []
    for seed, persona, batch in sources:
        name = batch[0].author
        subset = [r for r in rows if r.author == name]
        manifests.append(
            dict(
                author=name,
                split=batch[0].split,
                model="gpt-6.3-astra"
                if int(name[1:]) % 2
                else "gpt-6-luna"
                if name == "a02"
                else "gpt-6.2-sol",
                seed=seed,
                persona=persona,
                raw=len(batch),
                kept=len(subset),
                pairs=sum(bool(r.twin) for r in subset) // 2,
                held_words=sum(r.alias for r in subset),
                **{
                    key: removed[name, key]
                    for key in ("review", "alias", "legacy", "duplicate", "pattern", "near")
                },
            )
        )
    write(OUT / "authors.csv", manifests)
    with (CACHE / "commands.jsonl").open("w") as f:
        for r in rows:
            data = asdict(r)
            data.update(
                intent=NAMES[r.task],
                canonical=CANON[r.task],
                attributes=dict(zip([*ACTIONS, *FLAGS], r.labels(), strict=True)),
            )
            print(json.dumps(data, ensure_ascii=False), file=f)
    counts = []
    for split in ("train", "dev", "test"):
        for task in TASKS:
            subset = [r for r in rows if r.split == split and r.task == task]
            counts.append(
                dict(
                    split=split,
                    task=NAMES[task],
                    n=len(subset),
                    aliases=sum(r.alias for r in subset),
                    paired=sum(bool(r.twin) for r in subset),
                    **{f"flag_{flag}": sum(flag in r.flags for r in subset) for flag in FLAGS},
                )
            )
    write(OUT / "distribution.csv", counts)
    print(Counter(r.split for r in rows))


if __name__ == "__main__":
    build()
