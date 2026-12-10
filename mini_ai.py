import argparse, json
from pathlib import Path
import torch
from datasets import load_texts
from model import GPT, GPTConfig
from tokenizer import ByteBPETokenizer
from training.trainer import train
from training.checkpoint import load_checkpoint
from inference import generate

def main():
    p=argparse.ArgumentParser(prog="mini-ai")
    sub=p.add_subparsers(dest="command",required=True)
    t=sub.add_parser("train"); t.add_argument("--config",default="config/tiny.json")
    t.add_argument("--data",required=True); t.add_argument("--output",default="checkpoints")
    t.add_argument("--max-steps",type=int); t.add_argument("--resume")
    c=sub.add_parser("chat"); c.add_argument("--checkpoint",default="checkpoints/latest.pt")
    c.add_argument("--max-new-tokens",type=int,default=100)
    a=p.parse_args()
    if a.command=="train":
        cfg=json.loads(Path(a.config).read_text(encoding="utf-8"))
        texts=load_texts(a.data)
        if not texts: raise SystemExit("Dataset is empty.")
        train(texts,cfg,a.output,a.max_steps,a.resume)
    else:
        device="cuda" if torch.cuda.is_available() else "cpu"
        state=torch.load(a.checkpoint,map_location=device,weights_only=False)
        model=GPT(GPTConfig(**state["model_config"])).to(device)
        load_checkpoint(a.checkpoint,model,map_location=device)
        tok=ByteBPETokenizer.load(state["tokenizer_path"])
        print("Mini AI локально запущена. /exit — выход.")
        history=""
        while True:
            try: message=input("Ты: ").strip()
            except (EOFError,KeyboardInterrupt): break
            if message=="/exit": break
            history+=f"\nПользователь: {message}\nАссистент:"
            answer=generate(model,tok,history,a.max_new_tokens)
            answer=answer.split("\nПользователь:")[0].strip()
            print("AI:",answer); history+=" "+answer
if __name__=="__main__": main()
