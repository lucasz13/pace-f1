.PHONY: install pilot download-bulk test lint

install:
	uv sync --extra dev

pilot:
	uv run pace-f1 data download --config configs/data/pilot.yaml

download-bulk:
	uv run pace-f1 data download --config configs/data/default.yaml

test:
	uv run pytest -q

lint:
	uv run ruff check src tests
