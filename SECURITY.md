# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability, please email [mansianilpatil2425@gmail.com](mailto:mansianilpatil2425@gmail.com) with a description and reproduction steps. Do not open a public issue.

I will acknowledge receipt within 48 hours.

## Scope

This project uses **synthetic candidate data** for demonstration. No real personal information is included in this repository.

- API keys are loaded from environment variables, never committed
- The `.env.example` file documents all required variables without real values
- Docker images run as non-root where applicable

## Dependencies

Security updates to dependencies are tracked via Dependabot alerts when enabled.
