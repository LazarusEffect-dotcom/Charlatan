# Kaggle GPU Training Guide (TRYING_AGI)

This guide covers training both the **v3.0 Transformer Affective ANN (`AffectiveANNModel`)** and the **Causal Transformer Language Model + LoRA** on Kaggle GPU accelerators.

## 1. Training the v3.0 Transformer Affective ANN on Kaggle

Use [`kaggle_affective_trainer.ipynb`](kaggle_affective_trainer.ipynb) or [`kaggle_train_script.py`](kaggle_train_script.py):

1. Open Kaggle -> **Create -> New Notebook** and select **GPU T4 x2** or **P100**.
2. Optionally attach `praveengovi/emotions-dataset-for-nlp` (semicolon-delimited `.txt`) or any emotion `.csv` dataset. If none is attached and Internet is enabled, the trainer streams `dair-ai/emotion` from Hugging Face in memory.
3. Run all cells (or push automatically via `python kaggle_cloud_runner.py push`).
4. Download `/kaggle/working/trained_dynamic_affective_ann.pt` (v3.0 format, `1,489,749` parameters) and upload it in the Web Studio Training Studio (or pull via `python kaggle_cloud_runner.py pull`).

## 2. Training the Causal Transformer LM + LoRA on Kaggle

1. Attach this repository as a Kaggle dataset and enable GPU acceleration.
2. Prepare coding or conversational JSONL corpora (optionally normalizing with [`coding_dataset.py`](coding_dataset.py) or [`language_data.py`](language_data.py)).
3. Run Stage-1 pre-training with resumable checkpoints:

```bash
python train_language_model.py \
  --preset sweet_spot \
  --data /kaggle/input/YOUR_DATASET \
  --epochs 3 --batch-size 4 --grad-accum 4 \
  --grad-checkpoint --auto-resume \
  --output /kaggle/working/checkpoints_transformer
```

4. Run Stage-2 assistant-masked LoRA fine-tuning:

```bash
python finetune_lora.py \
  --base-checkpoint /kaggle/working/checkpoints_transformer/base_pretrained.pt \
  --data /kaggle/input/YOUR_CHAT_DATASET \
  --epochs 3 --batch-size 4 --lora-rank 8 \
  --grad-checkpoint \
  --output /kaggle/working/lora_output \
  --merge-output /kaggle/working/merged_transformer.pt
```

5. Keep `tokenizer.json` next to `base_pretrained.pt` or `merged_transformer.pt` when running [`generate_language.py`](generate_language.py) or [`transformer_chat.py`](transformer_chat.py).

## 3. Memory, Feedback & Honest Evaluation

- [`memory_engine.py`](memory_engine.py), [`feedback_engine.py`](feedback_engine.py), and [`autonomous_memory.py`](autonomous_memory.py) store conversations, scoped memories, and human-reviewed feedback queues in SQLite. Approved feedback can be exported as JSONL for future Stage-2 LoRA runs rather than silently mutating weights.
- Validation loss and perplexity measure token prediction only; always evaluate generated code or responses in an isolated test environment.
