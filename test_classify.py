"""Unit tests for the phishing email classifier."""

import json
import os
from pathlib import Path
from unittest.mock import MagicMock

import anthropic
import pytest

from classify import (
    CATEGORIES,
    CATEGORY_DESCRIPTIONS,
    VALID_CATEGORIES,
    build_classification_prompt,
    classify_batch,
    extract_json_array,
    load_existing_results,
    parse_eml,
    print_distribution,
    save_results,
)

# ---------------------------------------------------------------------------
# Fixtures & test data
# ---------------------------------------------------------------------------

BASIC_EML = b"""\
From: "Test Sender" <test@example.com>
To: victim@example.com
Subject: Test Phishing Email
Content-Type: text/plain; charset="utf-8"
Content-Transfer-Encoding: 7bit

This is the body of a test email.
"""

BASE64_EML = b"""\
From: "Bank Alerts" <alerts@fakebank.com>
To: victim@example.com
Subject: Your account has been compromised
Content-Type: text/html; charset="utf-8"
Content-Transfer-Encoding: base64

PGh0bWw+PGJvZHk+PHA+WW91ciBhY2NvdW50IGhhcyBiZWVuIGNvbXByb21pc2VkLiBD
bGljayBoZXJlIHRvIHZlcmlmeSB5b3VyIGlkZW50aXR5LjwvcD48L2JvZHk+PC9odG1s
Pg==
"""

HTML_EML = b"""\
From: "Promo" <promo@spam.com>
To: victim@example.com
Subject: You won a prize!
Content-Type: text/html; charset="utf-8"
Content-Transfer-Encoding: 7bit

<html><body>
<script>alert('xss')</script>
<style>body{color:red}</style>
<p>Congratulations! You have <b>won</b> a $1000 gift card.</p>
</body></html>
"""

MISSING_HEADERS_EML = b"""\
Content-Type: text/plain; charset="utf-8"

Just a body with no subject or from.
"""

MALFORMED_EML = b"""\
This is not a valid email at all.
Just some random bytes.
"""


@pytest.fixture
def tmp_eml(tmp_path):
    """Helper to write .eml content to a temp file and return the path."""
    def _write(content: bytes, name: str = "test.eml") -> str:
        path = tmp_path / name
        path.write_bytes(content)
        return str(path)
    return _write


@pytest.fixture
def mock_client():
    """Create a mock Anthropic client."""
    return MagicMock()


# ---------------------------------------------------------------------------
# parse_eml tests
# ---------------------------------------------------------------------------

class TestParseEml:
    def test_basic(self, tmp_eml):
        path = tmp_eml(BASIC_EML)
        result = parse_eml(path)

        assert result["filename"] == "test.eml"
        assert result["subject"] == "Test Phishing Email"
        assert "Test Sender" in result["from"]
        assert "test@example.com" in result["from"]
        assert "body of a test email" in result["body"]

    def test_base64_decoding(self, tmp_eml):
        path = tmp_eml(BASE64_EML, "base64.eml")
        result = parse_eml(path)

        assert result["filename"] == "base64.eml"
        assert "compromised" in result["subject"].lower()
        assert "verify your identity" in result["body"].lower()

    def test_html_stripping(self, tmp_eml):
        path = tmp_eml(HTML_EML, "html.eml")
        result = parse_eml(path)

        assert "<script>" not in result["body"]
        assert "<style>" not in result["body"]
        assert "<p>" not in result["body"]
        assert "<b>" not in result["body"]
        assert "Congratulations" in result["body"]
        assert "gift card" in result["body"]

    def test_missing_headers(self, tmp_eml):
        path = tmp_eml(MISSING_HEADERS_EML, "noheaders.eml")
        result = parse_eml(path)

        assert result["subject"] == ""
        assert result["from"] == ""
        assert "body with no subject" in result["body"]

    def test_malformed_file(self, tmp_eml):
        path = tmp_eml(MALFORMED_EML, "bad.eml")
        result = parse_eml(path)

        assert result["filename"] == "bad.eml"
        assert isinstance(result["subject"], str)
        assert isinstance(result["from"], str)
        assert isinstance(result["body"], str)

    def test_nonexistent_file(self):
        result = parse_eml("/nonexistent/path/fake.eml")
        assert result["filename"] == "fake.eml"
        assert result["subject"] == ""
        assert result["body"] == ""

    def test_body_truncation(self, tmp_eml):
        long_body = b"From: a@b.com\nSubject: test\nContent-Type: text/plain\n\n" + b"A" * 5000
        path = tmp_eml(long_body, "long.eml")
        result = parse_eml(path)

        assert len(result["body"]) <= 1500


# ---------------------------------------------------------------------------
# extract_json_array tests
# ---------------------------------------------------------------------------

class TestExtractJsonArray:
    def test_plain_array(self):
        assert extract_json_array('["a", "b"]') == ["a", "b"]

    def test_with_code_fence(self):
        text = '```json\n["a", "b"]\n```'
        assert extract_json_array(text) == ["a", "b"]

    def test_with_code_fence_no_lang(self):
        text = '```\n["a", "b"]\n```'
        assert extract_json_array(text) == ["a", "b"]

    def test_embedded_in_text(self):
        text = 'Here is the result: ["a", "b"] hope that helps'
        assert extract_json_array(text) == ["a", "b"]

    def test_empty_on_bad_input(self):
        assert extract_json_array("not json at all") == []

    def test_empty_on_object(self):
        assert extract_json_array('{"a": 1}') == []

    def test_whitespace_handling(self):
        text = '  \n  ["banking_financial"]  \n  '
        assert extract_json_array(text) == ["banking_financial"]


# ---------------------------------------------------------------------------
# build_classification_prompt tests
# ---------------------------------------------------------------------------

class TestBuildPrompt:
    def test_contains_all_categories(self):
        emails = [{"subject": "Test", "from": "a@b.com", "body": "hello"}]
        prompt = build_classification_prompt(emails)

        for cat in CATEGORIES:
            assert cat in prompt

    def test_contains_email_content(self):
        emails = [{"subject": "Win a prize!", "from": "scam@bad.com", "body": "Click here"}]
        prompt = build_classification_prompt(emails)

        assert "Win a prize!" in prompt
        assert "scam@bad.com" in prompt
        assert "Click here" in prompt

    def test_multiple_emails(self):
        emails = [
            {"subject": f"Subject {i}", "from": f"from{i}@test.com", "body": f"Body {i}"}
            for i in range(3)
        ]
        prompt = build_classification_prompt(emails)

        assert "[Email 1]" in prompt
        assert "[Email 2]" in prompt
        assert "[Email 3]" in prompt

    def test_requests_json_array(self):
        emails = [{"subject": "Test", "from": "a@b.com", "body": "hello"}]
        prompt = build_classification_prompt(emails)

        assert "JSON array" in prompt

    def test_mentions_multilingual(self):
        emails = [{"subject": "Test", "from": "a@b.com", "body": "hello"}]
        prompt = build_classification_prompt(emails)

        assert "language" in prompt.lower()

    def test_includes_unknown_category(self):
        emails = [{"subject": "Test", "from": "a@b.com", "body": "hello"}]
        prompt = build_classification_prompt(emails)

        assert "unknown_category" in prompt


# ---------------------------------------------------------------------------
# classify_batch tests
# ---------------------------------------------------------------------------

class TestClassifyBatch:
    def test_successful_classification(self, mock_client):
        mock_client.messages.create.return_value = MagicMock(
            content=[MagicMock(text='["banking_financial", "credential_harvesting"]')]
        )

        emails = [
            {"subject": "Bank alert", "from": "bank@fake.com", "body": "Points expire"},
            {"subject": "Verify account", "from": "sec@fake.com", "body": "Unusual login"},
        ]

        result = classify_batch(mock_client, emails)
        assert result == ["banking_financial", "credential_harvesting"]

    def test_unknown_category_returned(self, mock_client):
        mock_client.messages.create.return_value = MagicMock(
            content=[MagicMock(text='["unknown_category"]')]
        )

        emails = [{"subject": "???", "from": "a@b.com", "body": "random"}]
        assert classify_batch(mock_client, emails) == ["unknown_category"]

    def test_invalid_category_replaced(self, mock_client):
        mock_client.messages.create.return_value = MagicMock(
            content=[MagicMock(text='["not_a_real_category"]')]
        )

        emails = [{"subject": "Test", "from": "a@b.com", "body": "hello"}]
        assert classify_batch(mock_client, emails) == ["unknown_category"]

    def test_json_parse_error_retries(self, mock_client):
        bad = MagicMock(content=[MagicMock(text="not json")])
        good = MagicMock(content=[MagicMock(text='["prize_giveaway"]')])
        mock_client.messages.create.side_effect = [bad, good]

        emails = [{"subject": "You won!", "from": "a@b.com", "body": "Prize"}]
        assert classify_batch(mock_client, emails) == ["prize_giveaway"]
        assert mock_client.messages.create.call_count == 2

    def test_wrong_length_pads_with_unknown(self, mock_client):
        # Returns 1 category but we sent 2 emails — after retries, pads
        mock_client.messages.create.return_value = MagicMock(
            content=[MagicMock(text='["banking_financial"]')]
        )

        emails = [
            {"subject": "A", "from": "a@b.com", "body": "x"},
            {"subject": "B", "from": "c@d.com", "body": "y"},
        ]
        result = classify_batch(mock_client, emails)
        assert len(result) == 2
        assert result[0] == "banking_financial"
        assert result[1] == "unknown_category"

    def test_api_error_retries(self, mock_client):
        good = MagicMock(content=[MagicMock(text='["cryptocurrency"]')])
        mock_client.messages.create.side_effect = [
            anthropic.APIError(message="rate limit", request=MagicMock(), body=None),
            good,
        ]

        emails = [{"subject": "Claim BNB", "from": "a@b.com", "body": "Airdrop"}]
        assert classify_batch(mock_client, emails) == ["cryptocurrency"]

    def test_markdown_code_fence_stripped(self, mock_client):
        mock_client.messages.create.return_value = MagicMock(
            content=[MagicMock(text='```json\n["gambling_casino"]\n```')]
        )

        emails = [{"subject": "Free spins!", "from": "a@b.com", "body": "Casino bonus"}]
        assert classify_batch(mock_client, emails) == ["gambling_casino"]

    def test_all_valid_categories_accepted(self, mock_client):
        """Ensure every defined category is accepted by the validator."""
        for cat in CATEGORIES:
            mock_client.messages.create.return_value = MagicMock(
                content=[MagicMock(text=f'["{cat}"]')]
            )
            emails = [{"subject": "Test", "from": "a@b.com", "body": "test"}]
            result = classify_batch(mock_client, emails)
            assert result == [cat], f"Category {cat} was not accepted"


# ---------------------------------------------------------------------------
# Category definition tests
# ---------------------------------------------------------------------------

class TestCategoryDefinitions:
    def test_all_categories_have_descriptions(self):
        for cat in CATEGORIES:
            assert cat in CATEGORY_DESCRIPTIONS

    def test_no_duplicate_categories(self):
        assert len(CATEGORIES) == len(set(CATEGORIES))

    def test_categories_are_snake_case(self):
        import re
        for cat in CATEGORIES:
            assert re.match(r"^[a-z][a-z0-9_]*$", cat), f"Invalid format: {cat}"

    def test_unknown_category_in_list(self):
        assert "unknown_category" in CATEGORIES
        assert "unknown_category" in VALID_CATEGORIES


# ---------------------------------------------------------------------------
# Resumption tests
# ---------------------------------------------------------------------------

class TestResumption:
    def test_load_existing_results(self, tmp_path, monkeypatch):
        output_file = tmp_path / "output.json"
        output_file.write_text('{"sample-1.eml": "banking_financial"}')
        monkeypatch.setattr("classify.OUTPUT_FILE", output_file)

        results = load_existing_results()
        assert results == {"sample-1.eml": "banking_financial"}

    def test_load_skips_unknown_category(self, tmp_path, monkeypatch):
        """unknown_category entries are skipped so they get retried."""
        output_file = tmp_path / "output.json"
        output_file.write_text(
            '{"sample-1.eml": "banking_financial", "sample-2.eml": "unknown_category"}'
        )
        monkeypatch.setattr("classify.OUTPUT_FILE", output_file)

        results = load_existing_results()
        assert "sample-1.eml" in results
        assert "sample-2.eml" not in results

    def test_load_nonexistent_results(self, tmp_path, monkeypatch):
        monkeypatch.setattr("classify.OUTPUT_FILE", tmp_path / "nope.json")
        assert load_existing_results() == {}

    def test_load_corrupt_results(self, tmp_path, monkeypatch):
        output_file = tmp_path / "output.json"
        output_file.write_text("not valid json{{{")
        monkeypatch.setattr("classify.OUTPUT_FILE", output_file)

        assert load_existing_results() == {}

    def test_save_and_load_roundtrip(self, tmp_path, monkeypatch):
        output_file = tmp_path / "output.json"
        monkeypatch.setattr("classify.OUTPUT_FILE", output_file)

        data = {"sample-1.eml": "prize_giveaway", "sample-2.eml": "cryptocurrency"}
        save_results(data)
        assert load_existing_results() == data


# ---------------------------------------------------------------------------
# Distribution output test
# ---------------------------------------------------------------------------

class TestDistribution:
    def test_print_distribution(self, capsys):
        results = {
            "a.eml": "banking_financial",
            "b.eml": "banking_financial",
            "c.eml": "prize_giveaway",
            "d.eml": "credential_harvesting",
        }
        print_distribution(results)
        captured = capsys.readouterr()

        assert "CLASSIFICATION RESULTS" in captured.out
        assert "banking_financial" in captured.out
        assert "prize_giveaway" in captured.out
        assert "credential_harvesting" in captured.out
        assert "Total emails classified: 4" in captured.out


# ---------------------------------------------------------------------------
# Integration test with real samples
# ---------------------------------------------------------------------------

class TestRealSample:
    @pytest.mark.skipif(
        not Path("email/sample-1.eml").exists(),
        reason="Real sample files not available",
    )
    def test_parse_real_sample_1(self):
        result = parse_eml("email/sample-1.eml")

        assert result["filename"] == "sample-1.eml"
        assert result["subject"] != ""
        assert "BRADESCO" in result["subject"].upper() or "LIVELO" in result["subject"].upper()
        assert result["from"] != ""
        assert result["body"] != ""

    @pytest.mark.skipif(
        not Path("email/sample-100.eml").exists(),
        reason="Real sample files not available",
    )
    def test_parse_real_sample_100(self):
        result = parse_eml("email/sample-100.eml")

        assert result["filename"] == "sample-100.eml"
        assert result["subject"] != ""
        assert result["from"] != ""
