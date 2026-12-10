import random, time
from pathlib import Path
import torch
from model import GPT, GPTConfig
from tokenizer import ByteBPETokenizer
from .checkpoint import save_checkpoint, load_checkpoint

def _batch(data,batch_size,block_size,device):
    if len(data)<=block_size+1: raise ValueError("Not enough tokens for block_size; add more text or reduce context.")
    starts=torch.randint(0,len(data)-block_size-1,(batch_size,))
    x=torch.stack([data[i:i+block_size] for i in starts.tolist()])
    y=torch.stack([data[i+1:i+block_size+1] for i in starts.tolist()])
    return x.to(device),y.to(device)

@torch.no_grad()
def _evaluate(model,data,batch_size,block_size,device):
    model.eval(); values=[]
    for _ in range(4):
        x,y=_batch(data,batch_size,block_size,device); _,loss=model(x,y); values.append(loss.item())
    model.train(); return sum(values)/len(values)

def train(texts,config,output_dir="checkpoints",max_steps=None,resume=None):
    tc=config["training"]; mc=GPTConfig(**config["model"])
    random.seed(tc.get("seed",1337)); torch.manual_seed(tc.get("seed",1337))
    device="cuda" if torch.cuda.is_available() else "cpu"
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    tok=ByteBPETokenizer.train(texts,mc.vocab_size)
    mc.vocab_size=tok.vocab_size
    tok_path=out/"tokenizer.json"; tok.save(tok_path)
    ids=[v for text in texts for v in tok.encode(text+"\n")]
    data=torch.tensor(ids,dtype=torch.long)
    split=max(mc.block_size+2,int(len(data)*(1-tc.get("val_fraction",0.1))))
    split=min(split,len(data)-1)
    tr=data[:split]
    va=data[split:] if len(data)-split>mc.block_size+1 else tr
    model=GPT(mc).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=tc["learning_rate"],weight_decay=tc.get("weight_decay",0.01))
    step=0
    if resume:
        state=load_checkpoint(resume,model,opt,map_location=device)
        step=state["step"]
    steps_epoch=max(1,len(tr)//(tc["batch_size"]*mc.block_size))
    limit=step+max_steps if max_steps is not None else steps_epoch*tc.get("epochs",1)
    started=time.time()
    print(f"device={device} parameters={model.parameter_count():,} vocab={mc.vocab_size} tokens={len(data)}")
    while step<limit:
        model.train()
        x,y=_batch(tr,tc["batch_size"],mc.block_size,device)
        _,loss=model(x,y)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),tc.get("grad_clip",1.0))
        opt.step(); step+=1
        epoch=step//steps_epoch
        if step==1 or step%tc.get("eval_interval",10)==0 or step==limit:
            val=_evaluate(model,va,tc["batch_size"],mc.block_size,device)
            seen=step*tc["batch_size"]*mc.block_size
            print(f"step={step}/{limit} train_loss={loss.item():.4f} val_loss={val:.4f} tokens={seen} tok_per_sec={seen/max(time.time()-started,1e-6):.1f}")
        if step%tc.get("save_interval",20)==0 or step==limit:
            save_checkpoint(out/"latest.pt",model,opt,step,epoch,mc.to_dict(),tok_path)
    return model,tok
