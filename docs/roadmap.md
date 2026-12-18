# Roadmap

Curriculum inspiration: [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch).
Work lands in `transformer/` + `shaders/`, not per-chapter directories.

| Milestone | Book themes | Framework focus |
|-----------|-------------|-----------------|
| M0 Spine (done) | — | Bazel/Make, Tensor, CPU ops, Metal softmax/matmul, tiny GPT forward, demo/tests |
| M1 Text data | Ch. 2 | Richer tokenizer (BPE), dataset iterators, batching |
| M2 Attention | Ch. 3 | True multi-head split, causal masks, Metal attention kernels |
| M3 GPT training | Ch. 4–5 | Autograd or manual backward, AdamW, train loop on CPU then Metal |
| M4 Finetune | Ch. 6–7 | Classification / instruction SFT heads, eval harness |
| M5 Systems | extras | FlashAttention-style tiling, profiling, quantize |

Extra practice ideas go here after finishing the book.
