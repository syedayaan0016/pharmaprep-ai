"""JWT token-version revocation (production auth path)."""
from types import SimpleNamespace

from app.security import create_access_token, decode_access_token, token_version_matches


def test_token_carries_version_claim():
    payload = decode_access_token(create_access_token(42, {"ver": 3}))
    assert payload["sub"] == "42"
    assert payload["ver"] == 3


def test_matching_version_is_valid():
    assert token_version_matches({"ver": 2}, SimpleNamespace(token_version=2))


def test_old_token_is_rejected_after_revocation():
    assert not token_version_matches({"ver": 2}, SimpleNamespace(token_version=3))


def test_legacy_token_without_claim_counts_as_zero():
    assert token_version_matches({}, SimpleNamespace(token_version=0))
    assert not token_version_matches({}, SimpleNamespace(token_version=1))
    assert token_version_matches({"ver": 0}, SimpleNamespace(token_version=0))
