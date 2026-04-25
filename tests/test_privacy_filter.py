from zilla.security.privacy_filter import PrivacyFilter


def test_fallback_redacts_pii() -> None:
    text = "Email me at jane.doe@example.com or call 415-555-0142."
    result = PrivacyFilter._fallback_redact(text)
    assert "jane.doe@example.com" not in result.sanitized
    assert "[REDACTED:EMAIL]" in result.sanitized
    assert any(e["type"] == "EMAIL" for e in result.entities)
