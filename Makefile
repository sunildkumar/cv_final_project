UV ?= uv
PYTEST_ARGS ?=

.DEFAULT_GOAL := help
.PHONY: help setup sync test test-encoder test-hub lock

help:
	@printf '%s\n' \
	  'make setup  Install Python and sync development dependencies' \
	  'make sync   Sync development dependencies from uv.lock' \
	  'make test   Run CPU pytest tests (PYTEST_ARGS="-q" for extra options)' \
	  'make test-encoder  Run all tests with optional CPU V-JEPA dependencies' \
	  'make test-hub  Check native Hugging Face video datasets on CPU' \
	  'make lock   Regenerate uv.lock after dependency changes'

setup:
	$(UV) python install
	$(MAKE) sync

sync:
	$(UV) sync --locked --dev

test:
	CUDA_VISIBLE_DEVICES='' $(UV) run --locked pytest $(PYTEST_ARGS)

test-encoder:
	CUDA_VISIBLE_DEVICES='' $(UV) run --locked --extra encoder-cpu pytest $(PYTEST_ARGS)

test-hub:
	CUDA_VISIBLE_DEVICES='' HF_DATASETS_OFFLINE=1 $(UV) run --locked --extra hub pytest tests/test_libero_collection.py $(PYTEST_ARGS)

lock:
	$(UV) lock
