import torch

@torch.no_grad()
def generate(model,tokenizer,prompt="",max_new_tokens=100,temperature=0.8,top_k=40,top_p=0.9):
    if temperature<=0: raise ValueError("temperature must be positive")
    device=next(model.parameters()).device
    ids=tokenizer.encode(prompt) or [32]
    out=torch.tensor([ids],dtype=torch.long,device=device)
    model.eval()
    for _ in range(max_new_tokens):
        logits,_=model(out[:,-model.config.block_size:])
        logits=logits[:,-1,:]/temperature
        if top_k and top_k>0:
            k=min(top_k,logits.size(-1))
            cutoff=torch.topk(logits,k).values[:,-1,None]
            logits=logits.masked_fill(logits<cutoff,float("-inf"))
        if top_p and 0<top_p<1:
            sorted_logits,indices=torch.sort(logits,descending=True)
            probs=torch.softmax(sorted_logits,dim=-1)
            remove=probs.cumsum(-1)-probs>=top_p
            sorted_logits[remove]=float("-inf")
            filtered=torch.full_like(logits,float("-inf")); filtered.scatter_(1,indices,sorted_logits)
            logits=filtered
        nxt=torch.multinomial(torch.softmax(logits,dim=-1),1)
        out=torch.cat((out,nxt),dim=1)
    return tokenizer.decode(out[0,len(ids):].tolist())
