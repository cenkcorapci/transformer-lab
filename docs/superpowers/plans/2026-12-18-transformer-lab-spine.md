# Transformer Lab Spine Implementation Plan

> **For agentic workers:** Execute task-by-task. Steps use checkbox syntax.

**Goal:** Replace the CMake Metal playground with a Bazel + Makefile C++20/Metal transformer library spine (CPU reference + Metal backend), demo, and tests.

**Architecture:** `transformer/` library with core/ops/nn/data/gpu; `shaders/` → metallib; `apps:demo` and `tests` via Bazel; Makefile facade.

**Tech Stack:** C++20, Bazel 9 (bzlmod), GoogleTest, Apple Metal (objc++), Make

**Spec:** `docs/superpowers/specs/2026-12-18-transformer-lab-design.md`

**Global Constraints:**
- C++20, macOS Apple Silicon primary
- CPU always builds; Metal when frameworks available
- No Python runtime; no chapter folders
- Delete old CMake tree in the same change set

---

### Task 1: Greenfield Bazel skeleton + wipe CMake

**Files:** Delete CMake/old tree; create MODULE.bazel, .bazelrc, BUILD.bazel, Makefile, .gitignore updates, CI

- [ ] Remove CMakeLists.txt, cmake/, include/, src/, old apps/, benchmarks/, old tests/, old shaders/, old scripts that are CMake-only
- [ ] Add MODULE.bazel (googletest, apple_support/rules as needed), .bazelrc, root BUILD
- [ ] Add Makefile with build/test/demo/clean
- [ ] Rewrite CI to bazel build/test
- [ ] Commit

### Task 2: core Tensor + tests (TDD)

**Files:** `transformer/core/*`, `tests/tensor_test.cpp`

- [ ] Failing tests for shape/numel
- [ ] Implement Tensor, Device, Error
- [ ] `make test` passes for tensor
- [ ] Commit

### Task 3: CPU ops + tests

**Files:** `transformer/ops/*`, tests for matmul/softmax

- [ ] Implement CPU matmul, softmax, layernorm
- [ ] Tests: softmax sum, 2x2 matmul
- [ ] Commit

### Task 4: Metal gpu + one kernel

**Files:** `transformer/gpu/*`, `shaders/*.metal`, Bazel metallib rule

- [ ] Metal context/buffer/pipeline
- [ ] At least softmax or matmul Metal kernel
- [ ] Test Metal vs CPU when device available
- [ ] Commit

### Task 5: nn GPT forward + data stub + demo

**Files:** `transformer/nn/*`, `transformer/data/*`, `apps/demo_main.cpp`

- [ ] Linear, MHA, FFN, Block, GPTModel forward (CPU ops)
- [ ] Tokenizer stub
- [ ] Demo with --device flag
- [ ] `make demo` works
- [ ] Commit

### Task 6: Docs + final push

- [ ] README + roadmap rewrite
- [ ] Verify make build/test/demo
- [ ] Push to origin
