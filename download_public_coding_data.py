"""Optional Kaggle Internet-enabled download/conversion for public HF coding datasets."""
import argparse
from coding_dataset import prepare_pairs
from pathlib import Path
import json

def main():
    p=argparse.ArgumentParser(); p.add_argument('--dataset',default='HuggingFaceH4/CodeAlpaca_20K'); p.add_argument('--split',default='train'); p.add_argument('--output',default='/kaggle/working/coding_data/coding_pairs.jsonl'); p.add_argument('--limit',type=int,default=0); a=p.parse_args()
    try: from datasets import load_dataset
    except ImportError as e: raise SystemExit('Install datasets first: pip install datasets') from e
    ds=load_dataset(a.dataset,split=a.split)
    if a.limit: ds=ds.select(range(min(a.limit,len(ds))))
    pairs=prepare_pairs((dict(x,source=a.dataset) for x in ds))
    if len(pairs)<2: raise SystemExit('Dataset did not yield paired prompt/response records; inspect its schema and map its fields.')
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w',encoding='utf-8') as f:
        for x in pairs: f.write(json.dumps(x,ensure_ascii=False)+'\n')
    print(f'Wrote {len(pairs)} prompt/response pairs to {out}')
if __name__=='__main__': main()
