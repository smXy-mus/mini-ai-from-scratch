from pathlib import Path
import torch

def save_checkpoint(path,model,optimizer,step,epoch,config,tokenizer_path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    payload={"model":model.state_dict(),"optimizer":optimizer.state_dict(),
             "step":step,"epoch":epoch,"model_config":config,"tokenizer_path":str(tokenizer_path)}
    tmp=path.with_suffix(path.suffix+".tmp")
    torch.save(payload,tmp); tmp.replace(path)

def load_checkpoint(path,model,optimizer=None,map_location="cpu"):
    state=torch.load(path,map_location=map_location,weights_only=False)
    model.load_state_dict(state["model"])
    if optimizer is not None and state.get("optimizer"): optimizer.load_state_dict(state["optimizer"])
    return state
