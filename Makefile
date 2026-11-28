.PHONY: setup setup-venv mlflow jupyter mcp api test

setup:
	poetry install
	poetry run python -m ipykernel install --user --name finguard-ai --display-name "Python (FinGuard AI)"
	@echo "Setup complete! Copy .env.example to .env and run 'make mlflow' in a separate terminal."

setup-venv:
	python3 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r requirements.txt
	.venv/bin/pip install -e .
	.venv/bin/python -m ipykernel install --user --name finguard-ai --display-name "Python (FinGuard AI)"

mlflow:
	poetry run mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns --host 127.0.0.1 --port 5000

jupyter:
	poetry run jupyter lab

mcp:
	poetry run python src/finguard/mcp_server.py

api:
	poetry run uvicorn finguard.api:app --host 127.0.0.1 --port 8000 --reload

test:
	poetry run pytest -v
