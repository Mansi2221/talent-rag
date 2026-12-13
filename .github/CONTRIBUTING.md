# Contributing

Thanks for your interest in contributing to Talent RAG!

## Getting Started

1. Fork the repository
2. Create a feature branch: `git checkout -b feat/your-feature`
3. Make your changes
4. Run the linter: `ruff check . --exclude __pycache__ --exclude data --exclude docker`
5. Run the tests: `pytest tests/ -v`
6. Commit your changes with a descriptive message
7. Push and open a pull request

## Development Setup

```bash
# Clone your fork
git clone https://github.com/<your-username>/talent-rag.git
cd talent-rag

# Install dependencies
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

# Copy env file
cp .env.example .env
# Fill in your API keys

# Run with Docker
docker compose up
```

## Code Style

- Python code follows [Ruff](https://docs.astral.sh/ruff/) defaults
- Keep functions focused and well-named
- Add tests for new functionality

## Reporting Issues

Open a GitHub issue with:
- Steps to reproduce
- Expected vs actual behavior
- Python version and OS
