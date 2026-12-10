import json
from pathlib import Path
from collections import Counter

class ByteBPETokenizer:
    """Byte-level BPE: every UTF-8 byte is representable; merges are learned locally."""
    def __init__(self, merges=None):
        self.merges = list(merges or [])
        self.ranks = {tuple(pair): 256 + i for i, pair in enumerate(self.merges)}

    @property
    def vocab_size(self):
        return 256 + len(self.merges)

    @classmethod
    def train(cls, texts, vocab_size=300, min_frequency=2):
        if vocab_size < 256:
            raise ValueError("vocab_size must be >= 256")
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
                    if i + 1 < len(seq) and (seq[i], seq[i+1]) == pair:
                        out.append(new_id); i += 2
                    else:
                        out.append(seq[i]); i += 1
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
                if i+1 < len(tokens) and (tokens[i], tokens[i+1]) == pair:
                    out.append(rank); i += 2
                else:
                    out.append(tokens[i]); i += 1
            tokens = out
        return tokens

    def _bytes(self, idx):
        if idx < 256:
            return bytes([idx])
        left, right = self.merges[idx-256]
        return self._bytes(left) + self._bytes(right)

    def decode(self, ids):
        return b"".join(self._bytes(int(i)) for i in ids).decode("utf-8", errors="replace")

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({"format":"byte-bpe-v1","merges":self.merges}), encoding="utf-8")

    @classmethod
    def load(cls, path):
        obj = json.loads(Path(path).read_text(encoding="utf-8"))
        if obj.get("format") != "byte-bpe-v1":
            raise ValueError("Unsupported tokenizer format")
        return cls(obj["merges"])
