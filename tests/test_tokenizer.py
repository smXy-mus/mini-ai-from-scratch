from tokenizer import ByteBPETokenizer

def test_utf8_roundtrip():
    samples=["Привет, мир!","hello","данные для обучения"]
    tok=ByteBPETokenizer.train(samples,300,min_frequency=1)
    for sample in samples: assert tok.decode(tok.encode(sample))==sample
