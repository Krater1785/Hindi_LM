"""Byte-level BPE tokenizer, trained ONLY on the provided corpus.

Lossless by construction: every token is a byte sequence; decode simply
concatenates bytes, so decode(encode(text)) == text for any UTF-8 text.
Unknown bytes always fall back to the 256 base byte tokens.

Train once (from the starter folder):
    python tokenizer.py --train ../data/train_corpus.txt --vocab 2048

This saves bpe.json NEXT TO THIS FILE. load() picks it up automatically
(and falls back to the plain byte tokenizer if bpe.json is missing).
"""
import argparse
import json
import os
import re
from collections import Counter, defaultdict

_BPE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bpe.json")
# pre-tokenizer: whitespace-prefixed word chunks; partitions text exactly
_SPLIT = re.compile(r"\s*\S+|\s+")


class ByteTokenizer:
    vocab_size = 256

    def encode(self, text):
        return list(text.encode("utf-8"))

    def decode(self, ids):
        return bytes(ids).decode("utf-8", errors="replace")


class BPETokenizer:
    def __init__(self, merges):
        # merges: list of [a, b] in training order; token id = 256 + rank
        self.ranks = {(a, b): i for i, (a, b) in enumerate(merges)}
        self.vocab_size = 256 + len(merges)
        # id -> bytes table
        table = [bytes([i]) for i in range(256)]
        for a, b in merges:
            table.append(table[a] + table[b])
        self.table = table
        self._cache = {}

    def _bpe(self, seq):
        # seq: tuple of ints; repeatedly merge lowest-rank adjacent pair
        while len(seq) > 1:
            best, best_rank = None, None
            for pair in zip(seq, seq[1:]):
                r = self.ranks.get(pair)
                if r is not None and (best_rank is None or r < best_rank):
                    best, best_rank = pair, r
            if best is None:
                break
            new_id = 256 + best_rank
            out, i = [], 0
            while i < len(seq):
                if i < len(seq) - 1 and (seq[i], seq[i + 1]) == best:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(seq[i])
                    i += 1
            seq = tuple(out)
        return seq

    def encode(self, text):
        ids = []
        for piece in _SPLIT.findall(text):
            got = self._cache.get(piece)
            if got is None:
                got = self._bpe(tuple(piece.encode("utf-8")))
                if len(piece) < 32:
                    self._cache[piece] = got
            ids.extend(got)
        return ids

    def decode(self, ids):
        return b"".join(self.table[i] for i in ids).decode(
            "utf-8", errors="replace")


def train_bpe(text, vocab_size):
    n_merges = vocab_size - 256
    words = Counter(_SPLIT.findall(text))
    seqs = {w: tuple(w.encode("utf-8")) for w in words}
    pair_counts = Counter()
    pair_words = defaultdict(set)
    for w, seq in seqs.items():
        f = words[w]
        for p in zip(seq, seq[1:]):
            pair_counts[p] += f
            pair_words[p].add(w)
    merges = []
    for m in range(n_merges):
        if not pair_counts:
            break
        best = max(pair_counts, key=lambda p: (pair_counts[p], p))
        if pair_counts[best] < 2:
            break
        new_id = 256 + len(merges)
        merges.append(list(best))
        for w in list(pair_words[best]):
            seq, f = seqs[w], words[w]
            for p in zip(seq, seq[1:]):          # remove old contributions
                pair_counts[p] -= f
                if pair_counts[p] <= 0:
                    del pair_counts[p]
                pair_words[p].discard(w)
            out, i = [], 0                        # apply merge
            while i < len(seq):
                if i < len(seq) - 1 and (seq[i], seq[i + 1]) == best:
                    out.append(new_id); i += 2
                else:
                    out.append(seq[i]); i += 1
            seq = tuple(out)
            seqs[w] = seq
            for p in zip(seq, seq[1:]):          # add new contributions
                pair_counts[p] += f
                pair_words[p].add(w)
        if (m + 1) % 256 == 0:
            print(f"  merges: {m + 1}/{n_merges}")
    return merges


def load(path=None):
    p = path or _BPE_PATH
    if os.path.exists(p):
        with open(p) as f:
            return BPETokenizer(json.load(f)["merges"])
    return ByteTokenizer()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True, help="path to train_corpus.txt")
    ap.add_argument("--vocab", type=int, default=2048)
    args = ap.parse_args()
    text = open(args.train, encoding="utf-8").read()
    print(f"training BPE (vocab {args.vocab}) on {len(text.encode('utf-8')):,} bytes ...")
    merges = train_bpe(text, args.vocab)
    with open(_BPE_PATH, "w") as f:
        json.dump({"merges": merges}, f)
    tok = load()
    ids = tok.encode(text)
    assert tok.decode(ids) == text, "round-trip failed!"
    print(f"saved {_BPE_PATH}  vocab={tok.vocab_size}")
    print(f"corpus: {len(text.encode('utf-8')):,} bytes -> {len(ids):,} tokens "
          f"({len(text.encode('utf-8')) / len(ids):.2f} bytes/token)")