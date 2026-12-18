.PHONY: build test demo clean help

BAZEL ?= bazel

help:
	@echo "Targets:"
	@echo "  make build  - bazel build //..."
	@echo "  make test   - bazel test //tests/..."
	@echo "  make demo   - bazel run //apps:demo"
	@echo "  make clean  - bazel clean"

build:
	$(BAZEL) build //...

test:
	$(BAZEL) test //tests/...

demo:
	$(BAZEL) run //apps:demo -- --device=auto

clean:
	$(BAZEL) clean
