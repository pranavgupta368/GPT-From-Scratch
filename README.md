# Modern LLM From Scratch (PyTorch)

A decoder-only Large Language Model implemented completely from scratch in PyTorch.

This project was built to understand how modern language models work internally instead of relying on existing libraries.

## Features

- Character-level Tokenizer
- Rotary Positional Embeddings (RoPE)
- Grouped Query Attention (GQA)
- RMSNorm
- SwiGLU Feed Forward Network
- Residual Connections
- Causal Self Attention
- GPT-style Decoder Architecture
- Text Generation
- Training Pipeline

---

## Model Architecture

```
Input Tokens
      │
      ▼
Embedding
      │
      ▼
RoPE
      │
      ▼
Transformer Block × N
 ├── Grouped Query Attention
 ├── RMSNorm
 ├── SwiGLU
 └── Residual Connection
      │
      ▼
Final RMSNorm
      │
      ▼
Linear Head
      │
      ▼
Next Token Prediction
```

---

## Project Structure

```
LLM-From-Scratch/

├── config.py
├── dataset.py
├── train.py
├── generate.py
│
├── models/
│   ├── attention.py
│   ├── rope.py
│   ├── rmsnorm.py
│   ├── swiglu.py
│   ├── transformer.py
│   └── model.py
│
├── data/
│   └── shakespeare.txt
│
└── notebook/
    └── Transformers.ipynb
```

---

## Installation

```bash
git clone https://github.com/yourusername/Modern-LLM-From-Scratch.git

cd Modern-LLM-From-Scratch

pip install -r requirements.txt
```

---

## Train

```bash
python train.py
```

---

## Generate Text

```bash
python generate.py
```

---

## Components Implemented

- Token Embeddings
- RoPE
- Grouped Query Attention
- RMSNorm
- SwiGLU
- Transformer Blocks
- GPT Decoder
- Cross Entropy Loss
- AdamW Optimizer

---

## Future Improvements

- KV Cache
- Flash Attention
- Mixed Precision Training
- BPE Tokenizer
- Fine-tuning Support
- Sampling Strategies (Top-k / Top-p)

---

## References

- Attention Is All You Need
- RoFormer
- LLaMA
- PyTorch Documentation

---

If you found this project useful, consider giving it a ⭐.
