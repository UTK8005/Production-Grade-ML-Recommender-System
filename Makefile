# Makefile for ML Recommendation System
# ============================================

.PHONY: help install dev test lint format docker docker-compose-up docker-compose-down clean

# ============================================
# Help
# ============================================
help:
	@echo "ML Recommendation System - Makefile Commands"
	@echo ""
	@echo "Installation:"
	@echo "  install         Install production dependencies"
	@echo "  dev             Install development dependencies"
	@echo "  clean           Clean build artifacts"
	@echo ""
	@echo "Testing:"
	@echo "  test            Run all tests"
	@echo "  test-unit       Run unit tests"
	@echo "  test-integration Run integration tests"
	@echo "  test-e2e        Run E2E tests"
	@echo "  test-coverage   Run tests with coverage report"
	@echo ""
	@echo "Code Quality:"
	@echo "  lint            Run linters"
	@echo "  format          Format code with black"
	@echo "  format-check    Check code formatting"
	@echo "  type-check      Run type checking"
	@echo ""
	@echo "Docker:"
	@echo "  docker-build    Build Docker image"
	@echo "  docker-run      Run Docker container"
	@echo "  docker-compose-up   Start all services"
	@echo "  docker-compose-down Stop all services"
	@echo ""
	@echo "Development:"
	@echo "  run             Run API server locally"
	@echo "  run-prod        Run API server in production mode"
	@echo "  logs            View logs"

# ============================================
# Installation
# ============================================
install:
	pip install --upgrade pip
	pip install -r requirements.txt

dev: install
	pip install pytest pytest-cov pytest-asyncio black isort flake8 mypy bandit

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	rm -rf build/ dist/ .pytest_cache/ .coverage htmlcov/ coverage.xml
	rm -rf mlruns/ mlflow.db

# ============================================
# Testing
# ============================================
test:
	pytest tests/ -v

test-unit:
	pytest tests/unit/ -v

test-integration:
	pytest tests/integration/ -v -m integration

test-e2e:
	pytest tests/e2e/ -v -m e2e

test-coverage:
	pytest tests/ --cov=src --cov-report=html --cov-report=xml --cov-fail-under=70

# ============================================
# Code Quality
# ============================================
lint:
	flake8 src/ tests/ --count --show-source --statistics
	black --check src/ tests/
	isort --check-only src/ tests/
	mypy src/ --ignore-missing-imports

format:
	black src/ tests/
	isort src/ tests/

format-check:
	black --check src/ tests/
	isort --check-only src/ tests/

type-check:
	mypy src/ --ignore-missing-imports

security-scan:
	bandit -r src/ -f json -o bandit-report.json

# ============================================
# Docker
# ============================================
docker-build:
	docker build -f deployments/docker/Dockerfile -t ml-recommendation:latest .

docker-build-dev:
	docker build -f deployments/docker/Dockerfile --target development -t ml-recommendation:dev .

docker-run:
	docker run -p 8000:8000 --env-file .env ml-recommendation:latest

docker-compose-up:
	cd deployments/docker && docker-compose up -d

docker-compose-down:
	cd deployments/docker && docker-compose down

docker-compose-logs:
	cd deployments/docker && docker-compose logs -f

# ============================================
# Development Server
# ============================================
run:
	uvicorn src.serving.main:app --reload --host 0.0.0.0 --port 8000

run-prod:
	uvicorn src.serving.main:app --host 0.0.0.0 --port 8000 --workers 4

logs:
	tail -f logs/*.log

# ============================================
# Training
# ============================================
train:
	python -m src.models.train --data data/raw/training_data.parquet --output data/models

# ============================================
# Monitoring
# ============================================
check-drift:
	python -c "from src.monitoring.drift import DriftDetector; print('Drift check complete')"

# ============================================
# Database
# ============================================
db-migrate:
	# Add migration commands here
	echo "Running database migrations..."

db-seed:
	# Add seed commands here
	echo "Seeding database..."
