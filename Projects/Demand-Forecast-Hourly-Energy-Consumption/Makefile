.PHONY: help setup install data eda features baselines prophet xgb lstm ensemble evaluate serve app clean

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-30s\033[0m %s\n", $$1, $$2}'

setup:  ## Create conda environment
	conda env create -f environment.yml
	conda activate energy-forecast
	pip install -e .

install:  ## Install dependencies
	pip install -r requirements.txt

data:  ## Download and process data
	python src/data.py

eda:  ## Run exploratory data analysis
	jupyter nbconvert --execute notebooks/01-eda.ipynb --to notebook --inplace

features:  ## Generate features
	jupyter nbconvert --execute notebooks/02-features.ipynb --to notebook --inplace

baselines:  ## Train baseline models
	jupyter nbconvert --execute notebooks/03-baselines.ipynb --to notebook --inplace

prophet:  ## Train Prophet model
	jupyter nbconvert --execute notebooks/04-prophet.ipynb --to notebook --inplace

xgb:  ## Train XGBoost model
	jupyter nbconvert --execute notebooks/05-xgb.ipynb --to notebook --inplace

lstm:  ## Train LSTM model
	jupyter nbconvert --execute notebooks/06-lstm.ipynb --to notebook --inplace

ensemble:  ## Create ensemble model
	python src/models/ensemble.py

evaluate:  ## Run backtesting evaluation
	jupyter nbconvert --execute notebooks/07-backtests.ipynb --to notebook --inplace

train-all:  ## Train all models
	make baselines prophet xgb lstm ensemble

serve:  ## Start FastAPI server
	uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

app:  ## Start Streamlit app
	streamlit run app/streamlit_app.py

test:  ## Run tests
	pytest tests/ -v

format:  ## Format code
	black src/ app/ tests/
	flake8 src/ app/ tests/

clean:  ## Clean up
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	rm -rf .pytest_cache/
	rm -rf mlruns/

forecast:  ## Make forecast with best model
	python src/forecast.py --horizon 168 --output reports/forecast.json

docker-build:  ## Build Docker image
	docker build -t energy-forecast .

docker-run:  ## Run Docker container
	docker run -p 8000:8000 energy-forecast
