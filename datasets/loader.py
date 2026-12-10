import csv, json
from pathlib import Path

def _text(value):
    if isinstance(value,str): return value
    if isinstance(value,dict):
        keys=("text","content","prompt","completion","question","answer")
        parts=[str(value[k]) for k in keys if k in value and value[k] is not None]
        return "\n".join(parts) if parts else json.dumps(value,ensure_ascii=False)
    if isinstance(value,list): return "\n".join(filter(None,(_text(x) for x in value)))
    return str(value)

def load_texts(path):
    p=Path(path); ext=p.suffix.lower()
    if ext==".txt":
        s=p.read_text(encoding="utf-8-sig"); return [s] if s.strip() else []
    if ext==".jsonl":
        rows=[json.loads(x) for x in p.read_text(encoding="utf-8-sig").splitlines() if x.strip()]
    elif ext==".json":
        value=json.loads(p.read_text(encoding="utf-8-sig")); rows=value if isinstance(value,list) else [value]
    elif ext==".csv":
        with p.open(encoding="utf-8-sig",newline="") as f: rows=list(csv.DictReader(f))
    else: raise ValueError(f"Unsupported dataset format: {ext}")
    return [s for x in rows if (s:=_text(x)).strip()]
