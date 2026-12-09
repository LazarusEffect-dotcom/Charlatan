# Kaggle coding-RNN training guide

## Goal and limitations
Train the project's own affect-conditioned bidirectional-GRU encoder, additive attention and autoregressive GRU decoder on coding instruction/answer data. Generation remains local to this RNN; no hosted LLM is used. This is an experimental research baseline, not an equivalent to a modern code LLM. Its UTF-8 byte tokenizer makes long source files and code answers particularly expensive.

## 1. Kaggle setup
1. Upload the complete project folder as a Kaggle Dataset (or attach the project ZIP and extract it in a notebook).
2. Create a Kaggle Notebook, attach the project dataset and a public coding dataset, and select a GPU accelerator.
3. Enable Internet only if downloading from Hugging Face. Otherwise attach dataset files as Kaggle inputs.
4. Check each dataset card, licence, attribution, and usage restrictions before training.

## 2. Suggested public coding data
Start with one modest dataset and inspect examples before scaling:
- `HuggingFaceH4/CodeAlpaca_20K` — instruction/response coding examples.
- `iamtarun/python_code_instructions_18k_alpaca` — Python-focused instruction data; verify current availability and licence.
- `nickrosh/Evol-Instruct-Code-80k-v1` — coding instructions; verify current dataset card and licence.

No dataset is automatically trusted or downloaded. The optional helper below uses Hugging Face `datasets` when Kaggle Internet is enabled.

## 3. Project setup in Kaggle
Find the attached project root:
```python
import os, sys, torch
PROJECT = None
for root, dirs, files in os.walk('/kaggle/input'):
    if 'neural_response_generator.py' in files and 'kaggle_train.py' in files:
        PROJECT = root
        break
if PROJECT is None:
    raise FileNotFoundError('Attach the project dataset containing kaggle_train.py and neural_response_generator.py.')
sys.path.insert(0, PROJECT)
print('Torch:', torch.__version__, 'CUDA:', torch.cuda.is_available())
if torch.cuda.is_available(): print(torch.cuda.get_device_name(0))
```

## 4. Optional public dataset download
In a Kaggle cell (Internet enabled):
```bash
!pip -q install 'datasets>=2.18,<4.0'
!python /kaggle/input/YOUR_PROJECT_DATASET/download_public_coding_data.py \
  --dataset HuggingFaceH4/CodeAlpaca_20K \
  --output /kaggle/working/coding_pairs.jsonl
```
Replace `YOUR_PROJECT_DATASET` with the actual folder. Alternatively, attach a Kaggle dataset containing JSON, JSONL, or CSV files. The normalizer accepts prompt fields `user_text`, `prompt`, `instruction`, `question`, `query`, `input` and response fields `response`, `output`, `answer`, `completion`, `accepted_answer`, `solution`.

## 5. Train
For attached Kaggle input data:
```bash
!python /kaggle/input/YOUR_PROJECT_DATASET/kaggle_train.py \
  --input /kaggle/input --output /kaggle/working/rnn_output \
  --epochs 5 --batch-size 4 --lr 0.0003
```
For the downloaded JSONL, pass `--data /kaggle/working/coding_pairs.jsonl`. Start with batch size 2–4 and a few thousand examples. Reduce batch size if CUDA runs out of memory. The script makes a reproducible train/validation split, trains in mini-batches, clips gradients, uses mixed precision on CUDA, tracks validation loss/perplexity, and saves latest and best checkpoints.

## 6. Resume
```bash
!python /kaggle/input/YOUR_PROJECT_DATASET/kaggle_train.py \
  --input /kaggle/input --output /kaggle/working/rnn_output \
  --epochs 10 --batch-size 4 \
  --resume /kaggle/working/rnn_output/latest_checkpoint.pt
```
`--epochs` is the final target epoch count. Download `trained_neural_response_generator.pt` from Kaggle Output and place it beside the local project files under that exact name. Also retain `latest_checkpoint.pt` if you want to resume full optimizer/scheduler state.

## 7. Memory and feedback
`autonomous_memory.py` adds SQLite conversation history, scoped long-term memories, retrieval, deletion, and a feedback review queue. Corrected responses remain `pending` until explicitly approved. Export approved records and include the resulting JSONL in a later training run. This is human-governed continual-learning data collection; it does not update neural weights automatically. Back up the SQLite database and avoid storing secrets or sensitive data.

## 8. Evaluate honestly
Keep a separate final test set outside the training script for periodic evaluation. Inspect generated code, run unit tests in a sandbox, and check for insecure or destructive code. Validation loss and perplexity measure token prediction, not functional correctness or coding competence.
