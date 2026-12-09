"""Download and normalize public English language/conversation corpora.

Run with Kaggle Internet enabled. Dataset names and schemas can change upstream;
the script reports failures instead of silently creating fabricated examples.
"""
import argparse, json
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",default="/kaggle/working/trying_agi_data")
    p.add_argument("--tiny-stories",type=int,default=20000)
    p.add_argument("--fineweb-edu",type=int,default=0)
    p.add_argument("--daily-dialog",type=int,default=10000)
    p.add_argument("--openassistant",type=int,default=0)
    a=p.parse_args()
    try:
        from datasets import load_dataset
    except ImportError:
        raise SystemExit("Install dependencies first: pip install datasets")
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    target=out/"general_english.jsonl"; count=0
    def write(rows,limit,source):
        nonlocal count
        n=0
        with target.open("a",encoding="utf-8") as f:
            for row in rows:
                item=dict(row); item["source"]=source
                f.write(json.dumps(item,ensure_ascii=False)+"\n"); n+=1; count+=1
                if limit and n>=limit: break
        print(f"{source}: saved {n} records")
    if target.exists(): target.unlink()
    if a.tiny_stories:
        try:
            ds=load_dataset("roneneldan/TinyStories",split="train",streaming=True)
            write(ds,a.tiny_stories,"TinyStories")
        except Exception as e: print("TinyStories unavailable:",repr(e))
    if a.fineweb_edu:
        try:
            ds=load_dataset("HuggingFaceFW/fineweb-edu",name="sample-10BT",split="train",streaming=True)
            write(ds,a.fineweb_edu,"FineWeb-Edu")
        except Exception as e: print("FineWeb-Edu unavailable:",repr(e))
    if a.daily_dialog:
        try:
            ds=load_dataset("roskoN/dailydialog",split="train",streaming=True)
            write(ds,a.daily_dialog,"DailyDialog")
        except Exception as e:
            try:
                ds=load_dataset("daily_dialog",split="train",streaming=True)
                write(ds,a.daily_dialog,"DailyDialog")
            except Exception as e2: print("DailyDialog unavailable:",repr(e2))
    if a.openassistant:
        try:
            ds=load_dataset("OpenAssistant/oasst1",split="train",streaming=True)
            write(ds,a.openassistant,"OASST1")
        except Exception as e: print("OASST1 unavailable:",repr(e))
    if count==0: raise SystemExit("No datasets downloaded. Check Kaggle Internet and dataset access.")
    print("Wrote",count,"records to",target)
if __name__=="__main__": main()
