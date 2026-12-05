# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in Retrivellum, please **do not** open a public issue.
Instead, report it privately via GitHub Security Advisories on `jeromeprince777/retrivellum` or contact the repository maintainer directly.

Please include:
- A clear description of the issue and affected component.
- Steps to reproduce or a minimal proof-of-concept.
- Potential security or privacy impact.

## Security & Privacy Design Principles

Retrivellum processes evaluation datasets, retrieved source chunks, and generated LLM responses that may contain confidential or untrusted data:

1. **Local-First by Default:** No telemetry is collected, and no documents or traces are transmitted externally by default.
2. **Offline Safety:** Paid LLM providers and network calls are blocked in offline mode and require explicit opt-in authorization.
3. **Untrusted Data Handling:**
   - All HTML reports escape untrusted document text and model outputs via Jinja2 autoescaping with zero external CDN scripts or stylesheets.
   - YAML configuration and policies are parsed exclusively with `yaml.safe_load`.
   - Dataset and trace loaders enforce file size limits and path traversal protections.
   - SQLite history queries use parameterized statements only.
4. **Prompt Injection Resistance:** Retrieved chunks and generated responses are treated strictly as untrusted data and never executed as code or tool invocations.
5. **Redaction:** Sensitive tokens/PII patterns can be redacted from exported reports.

## Residual Risks

- Users running optional external LLM judges (e.g., LiteLLM/Ragas) are responsible for data governance with their chosen inference provider.
- Custom user-supplied Python adapter code executes with the privileges of the local Python process.
