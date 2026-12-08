.PHONY: setup setup-train setup-serve setup-ui data audit features baselines train eval test lint \
        fixture serve parity loadtest drift ui readme experiments deep

setup:
	uv sync --extra train --extra serve --extra ui
	uv run pre-commit install

data:
	uv run python -m bidengine.data.download
	uv run python -m bidengine.data.to_parquet

audit:
	uv run python -m bidengine.data.audit

features:
	uv run --extra train python -m bidengine.training.dataset

baselines:
	uv run python -m bidengine.training.baselines

train:
	uv run --extra train python -m bidengine.training.train

eval:
	uv run --extra train python -m bidengine.training.evaluate
	uv run --extra train python -m bidengine.training.experiments
	uv run python scripts/make_readme_results.py

fixture:
	uv run python scripts/make_synthetic_fixture.py
	uv run python scripts/make_real_fixture.py

lint:
	uv run ruff check .
	uv run ruff format --check .

test: lint
	uv run mypy
	uv run pytest

parity:
	uv run --extra serve pytest tests/test_parity.py -k parity

serve:
	docker compose up --build

K6 = docker run --rm -i --network 02-adtech-bid-engine_default      -v "$(CURDIR)/benchmarks:/b:ro" -v "$(CURDIR)/reports/k6:/out"      -e BASE_URL=http://api:8000 grafana/k6:0.55.0

loadtest:
	mkdir -p reports/k6
	for r in 100 200 400; do $(K6) run -e RPS=$$r -e DURATION=5m /b/bid.js --summary-export /out/rps$$r.json; done
	uv run python -m bidengine.monitoring.latency

drift:
	uv run --extra train python -m bidengine.monitoring.drift

ui:
	uv run --extra ui streamlit run src/bidengine/ui/app.py

experiments:
	uv run --extra train python -m bidengine.training.experiments

deep:
	uv run --extra train --extra deep python -m bidengine.training.deep all

readme:
	uv run python scripts/make_readme_results.py
