install:
	pip install -e ".[dev,pg]"

test:
	pytest

lint:
	ruff check .
	ruff format --check .

format:
	ruff format .
	ruff check --fix .

eval:
	earningsiq eval

demo:
	earningsiq demo

serve:
	uvicorn earningsiq.api:app --reload

db:
	docker compose up -d db

.PHONY: install test lint format eval demo serve db
