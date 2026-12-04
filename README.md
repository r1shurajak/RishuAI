# RishuAI

An educational GPT-style language model built from scratch in PyTorch, developed in a single Google Colab notebook.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/r1shurajak/RishuAI/blob/main/LLM_Development.ipynb)

## What's inside
- GPT-2 tokenization with `tiktoken`, plus a hand-written byte-pair-encoding (BPE) trainer
- Token and positional embeddings, causal and multi-head self-attention, feed-forward layers, and transformer blocks
- A `RishuAI` model class with a configurable size (the notebook starts with 256-dim embeddings, 4 heads, 2 layers)
- Training loops covering learning-rate scheduling, mixed precision, gradient accumulation, and early stopping
- Data: *The Verdict* (from the book's repo), cleaned Project Gutenberg text, and a 1% sample of TinyStories
- Instruction fine-tuning and chat fine-tuning
- Decoding: greedy, temperature, top-k, top-p, and repetition penalty

## Run it
1. Click the Colab badge above.
2. Choose a GPU runtime (the notebook was run on a T4).
3. Run the cells top to bottom.

Requirements: `torch`, `tiktoken`, `numpy`, `matplotlib`, `datasets`.

## Status
Work in progress. This is a learning project with a small model, so outputs are for demonstration, not production use. Trained checkpoints are saved to Google Drive from the notebook and are not included in this repo.

## Credits
Built while following Sebastian Raschka's *Build a Large Language Model (From Scratch)* and its companion repo, [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch). The notebook extends that material with additional training, sampling, and fine-tuning experiments.

## License
Apache License 2.0. See [LICENSE](LICENSE).
