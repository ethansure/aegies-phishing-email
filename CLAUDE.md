# Aegis - Phishing Pot Dataset

## Overview

This project is based on [rf-peixoto/phishing_pot](https://github.com/rf-peixoto/phishing_pot), a collection of real-world phishing email samples collected via honey pots. The dataset is intended for researchers and developers building phishing detection solutions.

**This is NOT a phishing template repository.** It is a research dataset.

## Project Structure

```
.
├── CLAUDE.md          # Project guide (this file)
├── README.md          # Original upstream README
├── LICENSE            # CC BY-NC 4.0 (Attribution-NonCommercial)
├── img/
│   └── phishing_pot.png   # Repository banner image
└── email/
    └── sample-{1..7063}.eml   # 7,063 phishing email samples (~290MB)
```

## Dataset Details

- **Format**: RFC 5322 `.eml` files (raw email with full headers and body)
- **Naming convention**: `sample-{N}.eml` where N is a sequential integer (1-7063, with some gaps)
- **Total samples**: 7,063 files
- **Total size**: ~290MB
- **Content**: Full email headers (Received chains, SPF/DKIM/DMARC results, X-headers) plus body content (typically base64-encoded or 7bit HTML)
- **Anonymization**: Recipient addresses replaced with `phishing@pot`
- **Date range**: Samples span from ~2022 through March 2025
- **Languages**: Multi-lingual (English, Portuguese, Dutch, and others)

## Key Email Fields for Analysis

When parsing `.eml` files, the most useful fields include:

- **Headers**: `From`, `To`, `Subject`, `Date`, `Reply-To`, `Return-Path`, `Sender`
- **Authentication**: `Authentication-Results` (SPF, DKIM, DMARC verdicts), `Received-SPF`
- **Routing**: `Received` chain (server hops, IPs, timestamps)
- **Content**: `Content-Type`, `Content-Transfer-Encoding`, body (HTML/text, often base64)
- **Exchange-specific**: `X-MS-Exchange-Organization-*`, `X-EOPAttributedMessage`

## Working with the Data

### Parsing emails in Python
```python
import email
from email import policy

with open("email/sample-1.eml", "r") as f:
    msg = email.message_from_file(f, policy=policy.default)

print(msg["Subject"])
print(msg["From"])
print(msg.get_body(preferencelist=("html", "plain")).get_content())
```

### Common analysis tasks
- Extract sender domains and IPs from `Received` headers
- Analyze SPF/DKIM/DMARC pass/fail rates
- Parse and classify phishing subject lines
- Extract URLs from HTML bodies for IOC feeds
- Cluster emails by sending infrastructure

## License

CC BY-NC 4.0 (Creative Commons Attribution-NonCommercial 4.0 International). Non-commercial use only. See `LICENSE` for full terms.

## Conventions

- When contributing new samples, anonymize all recipient addresses to `phishing@pot`
- Filename format: `sample-{N}.eml` (sequential numbering)
- Only `.eml` format is accepted (no `.msg`, `.pst`, etc.)
- Check base64-encoded content for embedded email addresses and replace them
