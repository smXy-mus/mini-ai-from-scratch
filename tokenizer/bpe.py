import json
from pathlib import Path
from collections import Counter


class ByteBPETokenizer:
    """Byte-level BPE. The 256 UTF-8 bytes are always available as base tokens."""

    FORMAT = "byte-bpe-v1"

    def __init__(self, merges=None):
        self.merges = [tuple(map(int, pair)) for pair in (merges or [])]
        self.ranks = {pair: 256 + i for i, pair in enumerate(self.merges)}
        self._validate_merges()

    def _validate_merges(self):
        for i, (left, right) in enumerate(self.merges):
            token_id = 256 + i
            if left < 0 or right < 0 or left >= token_id or right >= token_id:
                raise ValueError(f"Invalid BPE merge at index {i}: ({left}, {right})")

    @property
    def vocab_size(self):
        return 256 + len(self.merges)

    @classmethod
    def train(cls, texts, vocab_size=300, min_frequency=2):
        if vocab_size < 256:
            raise ValueError("vocab_size must be >= 256")
        if min_frequency < 1:
            raise ValueError("min_frequency must be >= 1")
        sequences = [list(t.encode("utf-8")) for t in texts if t]
        merges = []
        while 256 + len(merges) < vocab_size:
            counts = Counter(pair for seq in sequences for pair in zip(seq, seq[1:]))
            if not counts:
                break
            pair, count = counts.most_common(1)[0]
            if count < min_frequency:
                break
            new_id = 256 + len(merges)
            merges.append(pair)
            updated = []
            for seq in sequences:
                out, i = [], 0
                while i < len(seq):
                    if i + 1 < len(seq) and (seq[i], seq[i + 1]) == pair:
                        out.append(new_id)
                        i += 2
                    else:
                        out.append(seq[i])
                        i += 1
                updated.append(out)
            sequences = updated
        return cls(merges)

    def encode(self, text):
        tokens = list(text.encode("utf-8"))
        while len(tokens) > 1:
            candidates = [(self.ranks[p], p) for p in zip(tokens, tokens[1:]) if p in self.ranks]
            if not candidates:
                break
            rank, pair = min(candidates)
            out, i = [], 0
            while i < len(tokens):
                if i + 1 < len(tokens) and (tokens[i], tokens[i + 1]) == pair:
                    out.append(rank)
                    i += 2
                else:
                    out.append(tokens[i])
                    i += 1
            tokens = out
        return tokens

    def _bytes(self, idx):
        if idx < 0 or idx >= self.vocab_size:
            raise ValueError(f"Token id {idx} is outside vocabulary [0, {self.vocab_size})")
        if idx < 256:
            return bytes([idx])
        left, right = self.merges[idx - 256]
        return self._bytes(left) + self._bytes(right)

    def decode(self, ids):
        return b"".join(self._bytes(int(i)) for i in ids).decode("utf-8", errors="replace")

    def to_dict(self):
        return {"format": self.FORMAT, "merges": [list(pair) for pair in self.merges]}

    @classmethod
    def from_dict(cls, obj):
        if not isinstance(obj, dict) or obj.get("format") != cls.FORMAT:
            raise ValueError("Unsupported tokenizer format")
        return cls(obj.get("merges", []))

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
