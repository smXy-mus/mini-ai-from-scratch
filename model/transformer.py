from dataclasses import dataclass, asdict
import torch
from torch import nn
from torch.nn import functional as F

@dataclass
class GPTConfig:
    vocab_size: int = 300
    block_size: int = 64
    n_layer: int = 2
    n_head: int = 2
    n_embd: int = 64
    dropout: float = 0.1
    def to_dict(self): return asdict(self)

class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1=nn.LayerNorm(cfg.n_embd)
        self.attn=nn.MultiheadAttention(cfg.n_embd,cfg.n_head,dropout=cfg.dropout,batch_first=True)
        self.ln2=nn.LayerNorm(cfg.n_embd)
        self.mlp=nn.Sequential(nn.Linear(cfg.n_embd,4*cfg.n_embd),nn.GELU(),
                               nn.Linear(4*cfg.n_embd,cfg.n_embd),nn.Dropout(cfg.dropout))
        self.register_buffer("mask",torch.triu(torch.ones(cfg.block_size,cfg.block_size,dtype=torch.bool),1),persistent=False)
    def forward(self,x):
        n=x.size(1)
        y,_=self.attn(self.ln1(x),self.ln1(x),self.ln1(x),attn_mask=self.mask[:n,:n],need_weights=False)
        x=x+y
        return x+self.mlp(self.ln2(x))

class GPT(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        if cfg.n_embd % cfg.n_head: raise ValueError("n_embd must be divisible by n_head")
        self.config=cfg
        self.token=nn.Embedding(cfg.vocab_size,cfg.n_embd)
        self.position=nn.Embedding(cfg.block_size,cfg.n_embd)
        self.drop=nn.Dropout(cfg.dropout)
        self.blocks=nn.Sequential(*[Block(cfg) for _ in range(cfg.n_layer)])
        self.norm=nn.LayerNorm(cfg.n_embd)
        self.head=nn.Linear(cfg.n_embd,cfg.vocab_size,bias=False)
        self.head.weight=self.token.weight
        self.apply(self._init)
    def _init(self,m):
        if isinstance(m,(nn.Linear,nn.Embedding)):
            nn.init.normal_(m.weight,0.0,0.02)
            if isinstance(m,nn.Linear) and m.bias is not None: nn.init.zeros_(m.bias)
    def parameter_count(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    def forward(self,ids,targets=None):
        b,n=ids.shape
        if n>self.config.block_size: raise ValueError("Input exceeds block_size")
        pos=torch.arange(n,device=ids.device)
        x=self.drop(self.token(ids)+self.position(pos))
        logits=self.head(self.norm(self.blocks(x)))
        loss=F.cross_entropy(logits.reshape(-1,logits.size(-1)),targets.reshape(-1)) if targets is not None else None
        return logits,loss
