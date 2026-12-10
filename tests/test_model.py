import torch
from model import GPT,GPTConfig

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
