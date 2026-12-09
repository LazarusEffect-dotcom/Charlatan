# Kaggle pipeline additions

Added in this upgrade:
- `KAGGLE_3B_GRU_TRAINING.ipynb` — guided Kaggle notebook with GPU/BF16 detection, project discovery, smoke training, full-model feasibility gate, and INT4 export.
- `kaggle_train_3b.py` — dataset reader, tokenizer training, train/validation split, FP16 autocast on T4, gradient clipping, metrics, and resumable latest/best checkpoints for a smoke-size configuration. Full 3B mode performs a preflight and safely refuses unsupported hardware.
- `quantize_checkpoint_int4.py` — grouped symmetric packed-INT4 state-dict exporter.
- `test_kaggle_3b_pipeline.py` — INT4 packing/round-trip tests.
- `KAGGLE_3B_TRAINING_README.md` — setup, constraints, and commands.

The existing GRU/chat project files are retained. The pre-existing Password manager's `secret.key` and `vault.db` are intentionally excluded from this distributable archive for security; regenerate/restore those locally from your own secure backup if that application needs them.
