"""Batched, length-sorted, frozen embeddings. No truncation or fitting here.

Cache normalized CLS or mean vectors and optionally BGE-small contextual
tokens. Encode every distinct text once per backbone. Keep each source
cache independently so generation and encoding can overlap.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from mini_workbench.language_goals import MODEL, REVISION
from mini_workbench.transfer.phrases import BGE, BGE_REVISION

from .data import CACHE, CANON, bank, dataset, read_source

BACKBONES = {
    "small": (BGE, BGE_REVISION, Path("outputs/transfer/bge")),
    "base": ("BAAI/bge-base-en-v1.5", "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a", CACHE / "base"),
    "e5": ("intfloat/e5-base-v2", "f52bf8ec8c7124536f0efb74aca902b2995e5bcd", CACHE / "e5"),
    "mini": (MODEL, REVISION, Path("outputs/minilm")),
}


def path(name, shard):
    return CACHE / f"{name}-{shard}.npz"


def shards():
    yield "legacy", list(dict.fromkeys([*CANON, *bank.prompts()[:10].ravel().tolist()]))
    for i in range(1, 33):
        yield f"a{i:02d}", list(dict.fromkeys(r.text for r in read_source(i)[2]))


@torch.inference_mode()
def encode(name, source, revision, groups):
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(source, revision=revision)
    model = AutoModel.from_pretrained(source, revision=revision).eval()
    for shard, texts in groups:
        inputs = ["query: " + s for s in texts] if name == "e5" else texts
        ids = tokenizer(inputs)["input_ids"]
        width = max(map(len, ids))
        if width > model.config.max_position_embeddings:
            raise ValueError("Command exceeds encoder context")
        indices = np.argsort(list(map(len, ids)))
        vectors = np.empty((len(texts), model.config.hidden_size), "f")
        tokens = (
            np.zeros((len(texts), width, model.config.hidden_size), np.float16)
            if name == "small"
            else None
        )
        for i in range(0, len(texts), 64):
            ix = indices[i : i + 64]
            batch = tokenizer([inputs[j] for j in ix], return_tensors="pt", padding=True)
            state = model(**batch).last_hidden_state
            mask = batch.attention_mask.unsqueeze(-1)
            pooled = (state * mask).sum(1) / mask.sum(1) if name in ("e5", "mini") else state[:, 0]
            vectors[ix] = F.normalize(pooled).numpy()
            if tokens is not None:
                tokens[ix, : state.size(1)] = (F.normalize(state, dim=-1) * mask).numpy()
        output = {"texts": texts, "revision": revision, "vectors": vectors}
        if tokens is not None:
            output["tokens"] = tokens
        np.savez(path(name, shard), **output)
        print(name, shard, len(texts), width, flush=True)


def assemble():
    rows = dataset()
    prompts = bank.prompts()[:10].ravel().tolist()
    texts = [r.text for r in rows] + list(CANON) + prompts
    root = CACHE / "matrix"
    root.mkdir(exist_ok=True)
    for name, (_, revision, _) in BACKBONES.items():
        indices = {t: i for i, t in enumerate(dict.fromkeys(texts))}
        dest = np.array([indices[t] for t in texts])
        arrays = []
        longest = 0
        for shard, source in shards():
            with np.load(path(name, shard)) as f:
                if not np.array_equal(f["texts"], source) or f["revision"] != revision:
                    raise ValueError(f"Stale {name} embeddings for {shard}")
                if name == "small":
                    longest = max(longest, f["tokens"].shape[1])
                ix = [i for i, t in enumerate(source) if t in indices]
                keys = [indices[source[i]] for i in ix]
                arrays.append((shard, ix, keys, f["vectors"][ix]))
        out = np.full((len(indices), arrays[0][-1].shape[-1]), np.nan, dtype="f")
        if name == "small":
            tokens = np.zeros((len(indices), longest, out.shape[-1]), dtype=np.float16)
        for shard, ix, keys, values in arrays:
            out[keys] = values
            if name == "small":
                with np.load(path(name, shard)) as f:
                    block = f["tokens"][ix]
                    tokens[keys, : block.shape[1]] = block
        if not np.isfinite(out).all():
            raise ValueError("Missing sentence embedding")
        np.save(root / f"{name}.npy", out[dest])
        if name == "small":
            np.save(root / "tokens.npy", tokens[dest])
            del tokens
    np.save(root / "texts.npy", texts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--threads", type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    CACHE.mkdir(exist_ok=True, parents=True)
    for name, (model, revision, local) in BACKBONES.items():
        todo = [(shard, source) for shard, source in shards() if not path(name, shard).is_file()]
        if todo:
            encode(name, local if args.local else model, revision, todo)
    assemble()
