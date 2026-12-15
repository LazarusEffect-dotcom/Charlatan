"""Normalize public coding-instruction corpora into prompt/response JSONL."""
import csv, json, random
from pathlib import Path
PROMPT_KEYS=("user_text","prompt","instruction","question","query","input")
RESPONSE_KEYS=("response","output","answer","completion","accepted_answer","solution")
def _first(record,keys):
    for key in keys:
        value=record.get(key)
        if isinstance(value,str) and value.strip(): return value.strip()
    return ""
def normalize_record(record):
    if not isinstance(record,dict): return None
    prompt,response=_first(record,PROMPT_KEYS),_first(record,RESPONSE_KEYS)
    instr=record.get('instruction')
    extra=record.get('input')
    if (
        prompt
        and isinstance(instr, str)
        and instr.strip()
        and isinstance(extra, str)
        and extra.strip()
        and extra.strip() != prompt
    ):
        prompt += '\n\nAdditional context:\n' + extra.strip()
    if not prompt or not response or prompt==response: return None
    try:
        emotion_idx = int(record.get('emotion_idx', 4))
    except (TypeError, ValueError):
        emotion_idx = 4
    return {'user_text':prompt,'response':response,'emotion_idx':emotion_idx,'source':str(record.get('source','public_coding_dataset'))}
def read_records(path):
    path=Path(path)
    if path.suffix.lower()=='.jsonl':
        with path.open(encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    try: yield json.loads(line)
                    except json.JSONDecodeError: continue
    elif path.suffix.lower()=='.json':
        data=json.loads(path.read_text(encoding='utf-8'))
        if isinstance(data,list): yield from data
        elif isinstance(data,dict):
            for key in ('data','train','examples','records'):
                if isinstance(data.get(key),list): yield from data[key]; return
            yield data
    elif path.suffix.lower()=='.csv':
        with path.open(newline='',encoding='utf-8-sig') as f: yield from csv.DictReader(f)
def discover_records(input_dir):
    base=Path(input_dir)
    paths=[base] if base.is_file() else base.rglob('*')
    for path in paths:
        if path.is_file() and path.suffix.lower() in {'.jsonl','.json','.csv'}:
            try: yield from read_records(path)
            except (OSError,ValueError,UnicodeError,csv.Error): continue
def prepare_pairs(records,max_chars=12000):
    seen=set(); pairs=[]
    for raw in records:
        item=normalize_record(raw)
        if not item: continue
        item['user_text']=item['user_text'][:max_chars]; item['response']=item['response'][:max_chars]
        key=(item['user_text'],item['response'])
        if key not in seen: seen.add(key); pairs.append(item)
    return pairs
def split_pairs(pairs,validation_fraction=.05,seed=42):
    if len(pairs)<2: raise ValueError('At least two valid prompt/response pairs are required.')
    items=list(pairs); random.Random(seed).shuffle(items)
    n=min(max(1,round(len(items)*validation_fraction)),len(items)-1)
    return items[n:],items[:n]
