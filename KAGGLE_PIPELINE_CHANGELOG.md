# Kaggle Pipeline Changelog

## Current Architecture (v3.0 Transformer + LoRA)
- **`kaggle_affective_trainer.ipynb`** & **`kaggle_deployment/kaggle_affective_trainer.ipynb`**: Upgraded from legacy GRU/4096-vocab encoder to the exact v3.0 Transformer `AffectiveANNModel` (`vocab_size=8192`, `embed_dim=128`, 2-layer Pre-Norm TransformerEncoder, CRC32 `SubwordHashTokenizer`, `steering_head` with RK4 ODE supervision, and v3.0 checkpoint metadata). Added proper `.txt` (`text;emotion`) and `.csv` label parsing.
- **`kaggle_train_script.py`**: Synchronized tokenizer padding ID, `h_baseline` buffer, `.txt`/`.csv` dataset label parsing, and RK4-stepped `steering_head` training for 100% state-dict parity with `affective_ann_core.AffectiveANNModel`.
- **`kaggle_cloud_runner.py`**: Removed `shell=True` in `trigger_login()` and cleared stale `.pt` artifacts before pulling fresh Kaggle kernel outputs.
- **Language Model Track**: Legacy GRU/3B FSDP prototypes were replaced by the Causal Transformer + built-in LoRA pipeline (`transformer_language_model.py`, `bpe_tokenizer.py`, `train_language_model.py`, `finetune_lora.py`, `generate_language.py`, `transformer_chat.py`).
- **Security Note**: `Password manager/secret.key` and `vault.db` are intentionally excluded from git tracking via `.gitignore`.
