# Security Policy

## Supported Versions

Security fixes are applied to the current development branch and the most
recent tagged release.

## Reporting a Vulnerability

Do not open a public issue for a vulnerability or leaked credential. Use the
repository's private GitHub Security Advisory channel and include:

- affected revision and file;
- reproduction steps;
- expected impact;
- a proposed mitigation, if available.

Maintainers will acknowledge a complete report, assess impact, and coordinate a
fix before public disclosure.

## Sensitive Material

Never commit:

- passwords, API tokens, SSH keys, or cluster credentials;
- internal hostnames, private IP addresses, or user-specific absolute paths;
- licensed datasets or model weights;
- human-subject or personally identifiable data;
- experiment logs containing secrets or private storage topology.

Run `python scripts/check_open_source_readiness.py` before publication. The
scanner is a guardrail, not a replacement for human review.
