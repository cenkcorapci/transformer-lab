# transformer-lab

C++20 transformer framework for studying LLM internals (guided by
[LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch)) while practicing
**Apple Metal** on Apple Silicon.

No Python in the core runtime. Build with **Bazel**; day-to-day commands via **Make**.

## Quick start

```bash
# Prerequisites: Bazelisk/Bazel, full Xcode (not CLT-only) for Metal
#   sudo xcodebuild -license accept
#   sudo xcodebuild -downloadComponent MetalToolchain
#   sudo xcode-select -s /Applications/Xcode.app/Contents/Developer
make build
make test
make demo
```

CPU targets always build. Metal kernel compile/load is skipped gracefully until
the Xcode Metal toolchain is installed.

`make demo` runs a tiny GPT forward pass. Use `--device=cpu` or `--device=metal`
(default `auto` prefers Metal when available):

```bash
bazel run //apps:demo -- --device=cpu
bazel run //apps:demo -- --device=metal
```

## Layout

```
transformer-lab/
├── MODULE.bazel / BUILD.bazel / .bazelrc / Makefile
├── transformer/          # library
│   ├── core/             # Tensor, Device, Error
│   ├── data/             # ByteTokenizer stub
│   ├── ops/              # matmul, softmax, layernorm (CPU)
│   ├── nn/               # Linear, MHA, FFN, Block, GPT
│   └── gpu/              # Metal context + GPU ops
├── shaders/              # .metal kernels → metallib
├── apps/demo_main.cpp    # make demo
├── tests/                # make test (GoogleTest)
└── docs/                 # roadmap + design specs
```

## Make targets

| Target       | Action                      |
|--------------|-----------------------------|
| `make build` | `bazel build //...`         |
| `make test`  | `bazel test //tests/...`    |
| `make demo`  | `bazel run //apps:demo`     |
| `make clean` | `bazel clean`               |

## Study path

Book topics map to framework milestones in [`docs/roadmap.md`](docs/roadmap.md).
This repo is a general engine spine — not chapter-numbered folders.
