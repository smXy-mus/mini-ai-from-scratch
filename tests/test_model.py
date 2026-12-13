import torch
from model import GPT,GPTConfig
from training.trainer import _batch

def test_forward_backward():
    m=GPT(GPTConfig(vocab_size=260,block_size=16,n_layer=1,n_head=2,n_embd=16))
    x=torch.randint(0,260,(2,8)); logits,loss=m(x,x)
    assert logits.shape==(2,8,260)
    loss.backward()

def test_causal_attention():
    torch.manual_seed(2)
    m=GPT(GPTConfig(vocab_size=260,block_size=8,n_layer=1,n_head=2,n_embd=16,dropout=0)).eval()
    a=torch.tensor([[1,2,3,4]]); b=torch.tensor([[1,2,99,4]])
    x,_=m(a); y,_=m(b)
    assert torch.allclose(x[:,:2],y[:,:2],atol=1e-6)

def test_batch_accepts_exact_minimum_sequence():
    data=torch.arange(5)
    x,y=_batch(data,batch_size=3,block_size=4,device="cpu")
    assert x.shape==(3,4)
    assert y.shape==(3,4)
    assert torch.equal(y,x+1)

def test_batch_rejects_sequence_shorter_than_context():
    data=torch.arange(4)
    try:
        _batch(data,batch_size=1,block_size=4,device="cpu")
    except ValueError as exc:
        assert "Not enough tokens" in str(exc)
    else:
        raise AssertionError("Expected ValueError for insufficient token count")
