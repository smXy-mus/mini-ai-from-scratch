from tokenizer import ByteBPETokenizer


def test_utf8_roundtrip():
    samples = ["Привет, мир!", "hello", "данные для обучения"]
    tok = ByteBPETokenizer.train(samples, 300, min_frequency=1)
    for sample in samples:
        assert tok.decode(tok.encode(sample)) == sample


def test_tokenizer_serialization_is_stable():
    samples = ["Привет", "hello", "Привет hello"]
    original = ByteBPETokenizer.train(samples, 300, min_frequency=1)
    restored = ByteBPETokenizer.from_dict(original.to_dict())
    for sample in samples:
        assert restored.encode(sample) == original.encode(sample)
        assert restored.decode(restored.encode(sample)) == sample


def test_invalid_merge_is_rejected():
    try:
        ByteBPETokenizer.from_dict({
            "format": "byte-bpe-v1",
            "merges": [[256, 1]],
        })
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid merge should be rejected")
