"""A byte-level BPE tokenizer written from scratch.

This is the same family of algorithm used by GPT-2/3/4, Llama and DeepSeek:
start from raw bytes, then repeatedly merge the most frequent adjacent pair
into a new symbol. The result is a vocabulary that compresses common words
into single tokens while still being able to represent *any* byte sequence.

Design choices that matter:
  * byte-level: no "unknown token" is possible, any UTF-8 text round-trips.
  * word-frequency training: we count unique whitespace-delimited words and
    run merges over unique word types, not every character in the corpus.
    This is what makes BPE training tractable in pure Python.
  * an encode cache: real text repeats words constantly, so memoising the
    per-word merge result makes encoding roughly 10-50x faster.
"""

from __future__ import annotations

import heapq
import json
import re
from collections import Counter
from pathlib import Path

# GPT-2 style pre-tokenization: split text into "words" so merges never
# cross word boundaries. (Python's `re` has no \p{L}, so we spell out ASCII
# classes; unicode text still works because unmatched bytes fall through.)
WORD_RE = re.compile(
    r"'(?:[sdmt]|ll|ve|re)"      # contractions
    r"| ?[A-Za-z]+"              # words, with a leading space if present
    r"| ?[0-9]+"                 # numbers
    r"| ?[^\sA-Za-z0-9]+"        # punctuation / symbols
    r"|\s+(?!\S)"                # trailing whitespace
    r"|\s+"                      # any other whitespace run
)

DEFAULT_SPECIALS = ["<|end|>", "<|user|>", "<|assistant|>"]


def _merge_pair(tokens: tuple[int, ...], pair: tuple[int, int], new_id: int) -> tuple[int, ...]:
    """Replace every non-overlapping occurrence of `pair` with `new_id`."""
    out: list[int] = []
    i = 0
    n = len(tokens)
    while i < n:
        if i + 1 < n and tokens[i] == pair[0] and tokens[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(tokens[i])
            i += 1
    return tuple(out)


class BPETokenizer:
    """Byte-level BPE with optional special tokens."""

    def __init__(self, merges: list[tuple[int, int]] | None = None,
                 special_tokens: list[str] | None = None):
        self.merges: list[tuple[int, int]] = list(merges or [])
        self.special_tokens: list[str] = list(DEFAULT_SPECIALS if special_tokens is None else special_tokens)
        self._rebuild()

    # ------------------------------------------------------------------ vocab
    def _rebuild(self) -> None:
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for i, (a, b) in enumerate(self.merges):
            self.vocab[256 + i] = self.vocab[a] + self.vocab[b]
        self.rank: dict[tuple[int, int], int] = {p: i for i, p in enumerate(self.merges)}
        self.special_ids: dict[str, int] = {
            t: 256 + len(self.merges) + i for i, t in enumerate(self.special_tokens)
        }
        for tok, idx in self.special_ids.items():
            self.vocab[idx] = tok.encode("utf-8")
        # Parenthesised so re.split keeps the matched special token as a piece.
        self._special_re = (
            re.compile("(" + "|".join(re.escape(t) for t in sorted(self.special_tokens, key=len, reverse=True)) + ")")
            if self.special_tokens else None
        )
        self._cache: dict[str, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges) + len(self.special_tokens)

    @property
    def n_merges(self) -> int:
        return len(self.merges)

    # ------------------------------------------------------------------ train
    def train(self, text: str, vocab_size: int, verbose: bool = True) -> "BPETokenizer":
        """Learn `vocab_size - 256 - len(special_tokens)` merges from `text`."""
        target_merges = vocab_size - 256 - len(self.special_tokens)
        if target_merges < 1:
            raise ValueError("vocab_size too small")

        # Count unique words (pre-tokenized), then represent each as byte ids.
        word_freq = Counter(WORD_RE.findall(text))
        words: list[tuple[int, ...]] = []
        freqs: list[int] = []
        for word, count in word_freq.items():
            words.append(tuple(word.encode("utf-8")))
            freqs.append(count)

        # pair -> number of occurrences (weighted by word frequency)
        pair_counts: Counter[tuple[int, int]] = Counter()
        # pair -> ids of words containing that pair (for incremental updates)
        pair_words: dict[tuple[int, int], set[int]] = {}

        for wid, toks in enumerate(words):
            f = freqs[wid]
            for pair in zip(toks, toks[1:]):
                pair_counts[pair] += f
                pair_words.setdefault(pair, set()).add(wid)

        # Lazy max-heap: we push updates and discard stale entries on pop.
        heap: list[tuple[int, tuple[int, int]]] = [(-c, p) for p, c in pair_counts.items()]
        heapq.heapify(heap)

        merges: list[tuple[int, int]] = []
        while len(merges) < target_merges:
            best = None
            while heap:
                neg, pair = heap[0]
                if pair_counts.get(pair, 0) == -neg and -neg > 0:
                    best = pair
                    break
                heapq.heappop(heap)
            if best is None:
                break
            heapq.heappop(heap)

            new_id = 256 + len(merges)
            merges.append(best)
            affected = list(pair_words.get(best, ()))
            for wid in affected:
                old = words[wid]
                f = freqs[wid]
                new = _merge_pair(old, best, new_id)
                if new == old:
                    continue
                # remove old pair contributions
                for pair in zip(old, old[1:]):
                    pair_counts[pair] -= f
                    if pair_counts[pair] <= 0:
                        del pair_counts[pair]
                    else:
                        heapq.heappush(heap, (-pair_counts[pair], pair))
                    s = pair_words.get(pair)
                    if s is not None:
                        s.discard(wid)
                        if not s:
                            del pair_words[pair]
                # add new pair contributions
                for pair in zip(new, new[1:]):
                    pair_counts[pair] += f
                    pair_words.setdefault(pair, set()).add(wid)
                    heapq.heappush(heap, (-pair_counts[pair], pair))
                words[wid] = new

            if verbose and (len(merges) % 500 == 0 or len(merges) == target_merges):
                top = pair_counts.most_common(1)
                print(f"  merge {len(merges):>5}/{target_merges}  "
                      f"top pair {top[0][0] if top else None} x{top[0][1] if top else 0}  "
                      f"vocab {256 + len(merges) + len(self.special_tokens)}")

        self.merges = merges
        self._rebuild()
        return self

    # ----------------------------------------------------------------- encode
    def _encode_word(self, raw: bytes) -> list[int]:
        toks = list(raw)
        while len(toks) > 1:
            best_rank = None
            best_i = -1
            for i in range(len(toks) - 1):
                r = self.rank.get((toks[i], toks[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_i = i
            if best_rank is None:
                break
            toks = toks[:best_i] + [256 + best_rank] + toks[best_i + 2:]
        return toks

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        if self._special_re is not None:
            pieces = self._special_re.split(text)
            specials = set(self.special_tokens)
            for piece in pieces:
                if piece in specials:
                    ids.append(self.special_ids[piece])
                elif piece:
                    ids.extend(self._encode_plain(piece))
        else:
            ids.extend(self._encode_plain(text))
        return ids

    def _encode_plain(self, text: str) -> list[int]:
        out: list[int] = []
        cache = self._cache
        if len(cache) >= 250_000:
            cache.clear()
        for m in WORD_RE.finditer(text):
            word = m.group()
            cached = cache.get(word)
            if cached is None:
                cached = self._encode_word(word.encode("utf-8"))
                cache[word] = cached
            out.extend(cached)
        return out

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return [self.encode(t) for t in texts]

    # ----------------------------------------------------------------- decode
    def decode(self, ids: list[int] | tuple[int, ...]) -> str:
        return b"".join(self.vocab.get(int(i), b"") for i in ids).decode("utf-8", errors="replace")

    # ------------------------------------------------------------- persistence
    def save(self, path: str | Path) -> None:
        payload = {
            "merges": [[a, b] for a, b in self.merges],
            "special_tokens": self.special_tokens,
            "vocab_size": self.vocab_size,
        }
        Path(path).write_text(json.dumps(payload, indent=1))

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        payload = json.loads(Path(path).read_text())
        merges = [tuple(p) for p in payload["merges"]]
        return cls(merges, payload.get("special_tokens", DEFAULT_SPECIALS))

    def __repr__(self) -> str:  # pragma: no cover
        return f"BPETokenizer(vocab_size={self.vocab_size}, merges={len(self.merges)})"
