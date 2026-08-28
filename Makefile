.PHONY: install install-dev train train-full test lint api dashboard docker-up docker-down clean

install:
	pip install -r requirements.txt
	pip install -e .

install-dev:
	pip install -r requirements-dev.txt
	pip install -e .

train:
	python -m nids.train

train-full:
	python -m nids.train --full --tune

test:
	pytest tests/ -v --cov=src/nids --cov-report=term-missing

lint:
	ruff check src/ api/ dashboard/ tests/

api:
	uvicorn api.main:app --reload --port 8000

dashboard:
	streamlit run dashboard/streamlit_app.py

docker-up:
	docker compose up --build

docker-down:
	docker compose down

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	rm -rf .pytest_cache .ruff_cache *.egg-info
