# RTickle AI Moderation Service

A production-ready AI moderation service built with FastAPI, providing content moderation capabilities for the RTickle platform.

## Features

- **Multi-Model Support**: Champion/Challenger A/B testing with deterministic routing
- **PII Detection**: Comprehensive PII detection and redaction
- **External API Integration**: OpenAI, Google Cloud, Azure Content Moderator
- **SageMaker Integration**: Custom model training and deployment
- **Model Explainability**: LIME/SHAP integration for decision transparency
- **Production Ready**: Circuit breakers, retry logic, comprehensive monitoring

## Architecture

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   FastAPI App   │────│  AB Test Router  │────│  Champion Model │
│                 │    │                  │    │  (OpenAI/Google)│
└─────────────────┘    └──────────────────┘    └─────────────────┘
         │                       │                       │
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│  PII Detection  │    │  Challenger Model│    │  Model Registry │
│                 │    │  (SageMaker)     │    │                 │
└─────────────────┘    └──────────────────┘    └─────────────────┘
```

## Quick Start

### Prerequisites

- Python 3.11+
- Poetry (recommended) or pip
- AWS CLI configured
- Docker (for local development)

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd rtickle-ai-moderation

# Install dependencies
poetry install

# Or with pip
pip install -r requirements.txt

# Set up environment variables
cp .env.example .env
# Edit .env with your configuration

# Run the application
poetry run uvicorn src.main:app --reload --host 0.0.0.0 --port 8000
```

### Development Setup

```bash
# Install development dependencies
poetry install --with dev

# Run tests
poetry run pytest

# Run linting
poetry run black src tests
poetry run flake8 src tests
poetry run mypy src

# Run pre-commit hooks
poetry run pre-commit install
```

## API Documentation

Once the service is running, visit:
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

## Configuration

The service uses environment variables for configuration. See `.env.example` for all available options.

### Required Environment Variables

- `OPENAI_API_KEY`: OpenAI API key for text moderation
- `GOOGLE_CLOUD_CREDENTIALS`: Google Cloud service account JSON
- `AWS_ACCESS_KEY_ID`: AWS access key for SageMaker
- `AWS_SECRET_ACCESS_KEY`: AWS secret key for SageMaker
- `SAGEMAKER_ENDPOINT_NAME`: SageMaker endpoint name for challenger model

## Testing

```bash
# Run all tests
poetry run pytest

# Run with coverage
poetry run pytest --cov=src --cov-report=html

# Run specific test categories
poetry run pytest tests/unit/
poetry run pytest tests/integration/
poetry run pytest tests/e2e/
```

## Deployment

### Docker

```bash
# Build image
docker build -t rtickle-ai-moderation .

# Run container
docker run -p 8000:8000 --env-file .env rtickle-ai-moderation
```

### AWS ECS/Fargate

See `deployment/` directory for ECS task definitions and deployment scripts.

## Monitoring

The service exposes Prometheus metrics at `/metrics` and health checks at `/health`.

### Key Metrics

- `moderation_requests_total`: Total moderation requests
- `moderation_duration_seconds`: Request processing time
- `moderation_errors_total`: Error count by type
- `model_agreement_rate`: Champion/Challenger agreement rate
- `pii_detection_rate`: PII detection frequency

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Ensure all tests pass
6. Submit a pull request

## License

Proprietary - RTickle Inc.
