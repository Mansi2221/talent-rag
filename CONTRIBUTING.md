# Contributing

Thanks for your interest in contributing to Talent RAG!

## Getting Started

1. Fork the repository
2. Create a feature branch (`git checkout -b feat/your-feature`)
3. Set up the development environment: `pip install -e ".[dev]"`
4. Run tests: `pytest`
5. Commit your changes with clear messages
6. Open a Pull Request

## Guidelines

- Keep PRs focused — one feature or fix per PR
- Add tests for new functionality
- Follow the existing code style
- Update documentation for any API changes

## Architecture

- `api/` — FastAPI endpoints
- `rag/` — Core RAG pipeline (retrieval, reranking, generation)
- `indexing/` — Document processing and vector store management
- `eval/` — Evaluation suite and metrics
