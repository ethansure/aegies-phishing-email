#!/usr/bin/env python3
"""Phishing email classifier using Claude API.

Parses .eml files from the email/ directory, classifies each into a phishing
category using Claude's API in batches, and outputs results to output.json.
"""

import glob
import json
import logging
import os
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from email.parser import BytesParser
from email.policy import default as default_policy
from pathlib import Path

import anthropic
from bs4 import BeautifulSoup
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

CATEGORIES = [
    "credential_harvesting",
    "banking_financial",
    "prize_giveaway",
    "package_delivery",
    "cryptocurrency",
    "survey_scam",
    "healthcare_wellness",
    "dating_romance",
    "product_offer",
    "invoice_payment",
    "tech_support",
    "loan_financial_service",
    "business_proposal",
    "gambling_casino",
    "unknown_category",
]

CATEGORY_DESCRIPTIONS = {
    "credential_harvesting": "Account verification, security alerts, unusual sign-in, password reset, confirm identity, multi-factor auth request, account suspended/locked",
    "banking_financial": "Banking fraud, loyalty points expiring, credit card scams, account blocked, bank impersonation (Bradesco, Nubank, Chase, PayPal, etc.), money transfer alerts",
    "prize_giveaway": "Prize, reward, gift card, lottery winner, congratulations, you've been selected, exclusive offer, free item giveaway",
    "package_delivery": "Shipping/delivery notification, failed delivery, package tracking, courier impersonation (FedEx, DHL, UPS, USPS, Correos), customs fee",
    "cryptocurrency": "Crypto airdrop, NFT giveaway, blockchain scam, wallet verification, token claim, Bitcoin/ETH/BNB, mining reward, DeFi",
    "survey_scam": "Survey for reward, answer questions to win, market research reward, feedback incentive, opinion poll with prize",
    "healthcare_wellness": "Diet pills, weight loss, supplements, health products, hearing aids, pharmacy, CBD, keto, anti-aging, male enhancement",
    "dating_romance": "Romance, dating, adult content, singles nearby, relationship match, hookup, lonely hearts, explicit content",
    "product_offer": "Product spam, canvas prints, solar panels, discount offers, clearance sales, energy savings, home improvement deals, electronics deals",
    "invoice_payment": "Fake invoice, payment request, tax refund (IRPF, IRS), billing issue, receipt, outstanding balance, wire transfer request",
    "tech_support": "Software update, subscription renewal, license expired, storage full, antivirus alert, Microsoft/Apple/Google impersonation for tech issues",
    "loan_financial_service": "Quick loan, money lending, pre-approved credit, debt consolidation, refinance, mortgage offer, cash advance",
    "business_proposal": "Business partnership, investment opportunity, inheritance scam, beneficiary notification, 419 scam, crude oil deal, charity fraud",
    "gambling_casino": "Online casino, free spins, betting bonus, jackpot, slots, poker, sports betting, royal bonus",
    "unknown_category": "Does not clearly fit any of the above categories",
}

VALID_CATEGORIES = set(CATEGORIES)

BATCH_SIZE = 10
MAX_BODY_CHARS = 1500
MAX_WORKERS = 5
MAX_RETRIES = 3
EMAIL_DIR = Path(__file__).parent / "email"
OUTPUT_FILE = Path(__file__).parent / "output.json"
MODEL = "claude-sonnet-4-20250514"


def parse_eml(filepath: str) -> dict:
    """Parse an .eml file and extract subject, sender, and body text."""
    result = {
        "filename": os.path.basename(filepath),
        "subject": "",
        "from": "",
        "body": "",
    }

    try:
        with open(filepath, "rb") as f:
            msg = BytesParser(policy=default_policy).parse(f)
    except Exception as e:
        logger.warning("Failed to parse %s: %s", filepath, e)
        return result

    result["subject"] = msg.get("Subject", "") or ""
    result["from"] = msg.get("From", "") or ""

    body_parts = []
    try:
        for part in msg.walk():
            content_type = part.get_content_type()
            if content_type in ("text/plain", "text/html"):
                try:
                    payload = part.get_payload(decode=True)
                    if payload is None:
                        continue
                    charset = part.get_content_charset() or "utf-8"
                    text = payload.decode(charset, errors="ignore")

                    if content_type == "text/html":
                        soup = BeautifulSoup(text, "html.parser")
                        for tag in soup(["script", "style"]):
                            tag.decompose()
                        text = soup.get_text(separator=" ", strip=True)

                    if text.strip():
                        body_parts.append(text.strip())
                except Exception:
                    continue
    except Exception as e:
        logger.warning("Failed to extract body from %s: %s", filepath, e)

    result["body"] = " ".join(body_parts)[:MAX_BODY_CHARS]
    return result


def build_classification_prompt(emails: list) -> str:
    """Build the prompt for classifying a batch of emails."""
    category_list = "\n".join(
        f"  \"{cat}\": {CATEGORY_DESCRIPTIONS[cat]}" for cat in CATEGORIES
    )

    email_sections = []
    for i, em in enumerate(emails, 1):
        email_sections.append(
            f"[Email {i}]\n"
            f"Subject: {em['subject']}\n"
            f"From: {em['from']}\n"
            f"Body: {em['body']}"
        )

    emails_text = "\n\n".join(email_sections)

    return f"""Classify each phishing email into exactly one category. The emails may be in any language (English, Portuguese, German, Dutch, French, Spanish, etc.).

Categories:
{category_list}

{emails_text}

Return ONLY a JSON array with exactly {len(emails)} strings. Each string must be one of the category names listed above. Use "unknown_category" only if the email truly does not fit any other category.

Output format example: ["banking_financial", "credential_harvesting", "prize_giveaway"]"""


def extract_json_array(text: str) -> list:
    """Extract a JSON array from LLM response text, handling markdown fences."""
    text = text.strip()

    # Strip markdown code fences
    if text.startswith("```"):
        lines = text.split("\n")
        # Remove first line (```json or ```) and last line (```)
        lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    # Try direct parse
    try:
        result = json.loads(text)
        if isinstance(result, list):
            return result
    except json.JSONDecodeError:
        pass

    # Try to find array in the text
    match = re.search(r'\[.*\]', text, re.DOTALL)
    if match:
        try:
            result = json.loads(match.group())
            if isinstance(result, list):
                return result
        except json.JSONDecodeError:
            pass

    return []


def classify_batch(client: anthropic.Anthropic, emails: list) -> list:
    """Classify a batch of emails using Claude API. Returns list of categories."""
    prompt = build_classification_prompt(emails)

    for attempt in range(MAX_RETRIES):
        try:
            response = client.messages.create(
                model=MODEL,
                max_tokens=1024,
                messages=[{"role": "user", "content": prompt}],
            )
            text = response.content[0].text
            categories = extract_json_array(text)

            if len(categories) != len(emails):
                logger.warning(
                    "Response length mismatch: expected %d, got %d. Raw: %s",
                    len(emails), len(categories), text[:200],
                )
                if attempt < MAX_RETRIES - 1:
                    time.sleep(2 ** attempt)
                    continue
                # Pad or truncate
                if len(categories) > len(emails):
                    categories = categories[:len(emails)]
                else:
                    categories.extend(["unknown_category"] * (len(emails) - len(categories)))

            # Validate each category
            return [
                c if c in VALID_CATEGORIES else "unknown_category"
                for c in categories
            ]

        except (json.JSONDecodeError, KeyError, IndexError) as e:
            logger.warning("Parse error (attempt %d): %s", attempt + 1, e)
            if attempt < MAX_RETRIES - 1:
                time.sleep(2 ** attempt)
                continue
            return ["unknown_category"] * len(emails)

        except anthropic.APIError as e:
            logger.warning("API error (attempt %d): %s", attempt + 1, e)
            if attempt < MAX_RETRIES - 1:
                time.sleep(2 ** attempt)
                continue
            return ["unknown_category"] * len(emails)

    return ["unknown_category"] * len(emails)


def load_existing_results() -> dict:
    """Load existing output.json for resumption support.

    Only loads entries that were successfully classified (not unknown_category).
    This way, re-running will retry previously failed classifications.
    """
    if OUTPUT_FILE.exists():
        try:
            with open(OUTPUT_FILE) as f:
                data = json.load(f)
            # Only keep successfully classified entries
            return {k: v for k, v in data.items() if v != "unknown_category"}
        except (json.JSONDecodeError, OSError):
            pass
    return {}


def save_results(results: dict):
    """Save results to output.json."""
    with open(OUTPUT_FILE, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


def print_distribution(results: dict):
    """Print category distribution summary."""
    dist = Counter(results.values())
    total = len(results)

    print("\n" + "=" * 60)
    print("CLASSIFICATION RESULTS")
    print("=" * 60)
    print(f"Total emails classified: {total}")
    print("-" * 60)
    print(f"{'Category':<30} {'Count':>6} {'Percent':>8}")
    print("-" * 60)
    for cat, count in dist.most_common():
        print(f"{cat:<30} {count:>6} {100 * count / total:>7.1f}%")
    print("=" * 60)


def main():
    # Validate API key upfront
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        logger.error(
            "ANTHROPIC_API_KEY environment variable is not set. "
            "Please set it before running:\n"
            "  export ANTHROPIC_API_KEY=sk-ant-..."
        )
        sys.exit(1)

    # Quick connectivity check
    client = anthropic.Anthropic(api_key=api_key)
    try:
        client.messages.create(
            model=MODEL,
            max_tokens=10,
            messages=[{"role": "user", "content": "Reply with: ok"}],
        )
        logger.info("API connection verified.")
    except Exception as e:
        logger.error("API connection failed: %s", e)
        sys.exit(1)

    eml_files = sorted(glob.glob(str(EMAIL_DIR / "*.eml")))
    logger.info("Found %d .eml files", len(eml_files))

    if not eml_files:
        logger.error("No .eml files found in %s", EMAIL_DIR)
        sys.exit(1)

    # Load existing results for resumption (skips unknown_category for retry)
    results = load_existing_results()
    already_done = set(results.keys())
    if already_done:
        logger.info("Resuming: %d already classified, skipping", len(already_done))

    # Parse emails, skip already classified
    logger.info("Parsing .eml files...")
    emails = []
    for fp in tqdm(eml_files, desc="Parsing"):
        filename = os.path.basename(fp)
        if filename in already_done:
            continue
        emails.append(parse_eml(fp))

    if not emails:
        logger.info("All files already classified. Nothing to do.")
        print_distribution(results)
        return

    logger.info("Classifying %d emails in batches of %d...", len(emails), BATCH_SIZE)

    # Chunk into batches
    batches = [emails[i : i + BATCH_SIZE] for i in range(0, len(emails), BATCH_SIZE)]

    progress = tqdm(total=len(batches), desc="Classifying")

    def process_batch(batch):
        categories = classify_batch(client, batch)
        return list(zip([e["filename"] for e in batch], categories))

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(process_batch, batch): batch for batch in batches}

        for future in as_completed(futures):
            try:
                batch_results = future.result()
                for filename, category in batch_results:
                    results[filename] = category
            except Exception as e:
                batch = futures[future]
                logger.error("Batch failed: %s", e)
                for em in batch:
                    results[em["filename"]] = "unknown_category"

            progress.update(1)

            # Periodic save every 50 batches
            if progress.n % 50 == 0:
                save_results(results)

    progress.close()
    save_results(results)

    logger.info("Classification complete. Results saved to %s", OUTPUT_FILE)
    print_distribution(results)


if __name__ == "__main__":
    main()
