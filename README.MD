# Transformer in NumPy

A decoder-only transformer built from scratch in NumPy. Every backward pass is written by hand (no autograd), and the components are checked against PyTorch references in `float64`.


<p align="center">
  <img src="img/banner.jpg" width="100%" alt="Transformer in NumPy banner">
</p>

## Features

- Token embedding with weight tying to the output head
- Multi-head causal self-attention with rotary position embeddings (RoPE)
- Pre-norm decoder blocks with residual connections
- LayerNorm and RMSNorm
- GELU feed-forward network, plus a SwiGLU implementation
- Cross-entropy loss, SGD and AdamW
- Byte-level BPE tokenizer (512 tokens), trained on the training split only
- Greedy text generation

## Architecture

```mermaid
flowchart TD
    A[Token IDs] --> B[Embedding]
    B --> C[LayerNorm]
    C --> D[Causal self-attention + RoPE]
    D --> E((+))
    B --> E
    E --> F[LayerNorm]
    F --> G[FFN: GELU]
    G --> H((+))
    E --> H
    H -->|repeat for each block| C
    H --> I[Final LayerNorm]
    I --> J[Linear head, tied weights]
    J --> K[Logits]
```

## Getting started

Requires Python 3.12+ and NumPy 2.0+.

```bash
git clone https://github.com/hariomlohardev/transformer_in_numpy.git
cd transformer_in_numpy
pip install numpy tokenizers matplotlib
python main.py
```

> The data and tokenizer paths currently use Windows-style backslashes. On Linux or macOS, change them to `/` in `main.py` and `nn/data_loader.py`.

Default configuration (`Config` in `main.py`):

| Setting | Value |
|---|---|
| Vocabulary size | 512 |
| Context length | 32 |
| Embedding size | 64 |
| Attention heads | 4 |
| Decoder blocks | 2 |
| Batch size | 64 |

## Testing

```bash
pip install torch pytest
python -m pytest -s
```

Each test gives the NumPy module and a PyTorch reference the same inputs and weights, then compares outputs and, where applicable, gradients.

Tests cover: Linear, Embedding, softmax, LayerNorm, RMSNorm, RoPE, multi-head attention, FFN (GELU), decoder block and tokenizer round-trip.





## Author

**Hariom Lohar**

- GitHub: [@hariomlohardev](https://github.com/hariomlohardev)
- LinkedIn: Hariom Lohar(https://linkedin.com/in/hariomlohar)
- Email: hariomlohar.new@gmail.com
- Portfolio: [hariomlohardev.github.io](https://hariomlohardev.github.io/)

Feel free to open an issue or reach out if you have questions or suggestions!
