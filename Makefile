UV ?= uv
PYTEST_ARGS ?=

.DEFAULT_GOAL := help
.PHONY: help setup sync test lock

help:
	@printf '%s\n' \
	  'make setup  Install Python and sync development dependencies' \
	  'make sync   Sync development dependencies from uv.lock' \
	  'make test   Run CPU pytest tests (PYTEST_ARGS="-q" for extra options)' \
	  'make lock   Regenerate uv.lock after dependency changes'

setup:
	$(UV) python install
	$(MAKE) sync

sync:
	$(UV) sync --locked --dev

test:
	CUDA_VISIBLE_DEVICES='' $(UV) run --locked pytest $(PYTEST_ARGS)

lock:
	$(UV) lock
