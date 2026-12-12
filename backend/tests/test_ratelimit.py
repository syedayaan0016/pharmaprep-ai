"""Login throttling: sliding-window unit tests plus API integration."""
import json
import secrets

import pytest

from app import api
from app.ratelimit import SlidingWindowLimiter, reset_login_limits

from conftest import call, make_user


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


@pytest.fixture(autouse=True)
def clean_limits():
    reset_login_limits()
    yield
    reset_login_limits()


def test_limiter_blocks_after_limit():
    clock = FakeClock()
    limiter = SlidingWindowLimiter(limit=3, window_seconds=60, clock=clock)
    key = "email:a@example.com"
    for _ in range(3):
        assert limiter.retry_after(key) == 0
        limiter.fail(key)
    assert limiter.retry_after(key) > 0


def test_limiter_window_expiry_unblocks():
    clock = FakeClock()
    limiter = SlidingWindowLimiter(limit=2, window_seconds=60, clock=clock)
    key = "k"
    limiter.fail(key)
    clock.advance(10)
    limiter.fail(key)
    assert limiter.retry_after(key) > 0
    clock.advance(51)  # the first attempt falls out of the window
    assert limiter.retry_after(key) == 0


def test_limiter_success_clears_failures():
    clock = FakeClock()
    limiter = SlidingWindowLimiter(limit=2, window_seconds=60, clock=clock)
    limiter.fail("k")
    limiter.fail("k")
    assert limiter.retry_after("k") > 0
    limiter.succeed("k")
    assert limiter.retry_after("k") == 0


def test_limiter_keys_are_independent():
    clock = FakeClock()
    limiter = SlidingWindowLimiter(limit=1, window_seconds=60, clock=clock)
    limiter.fail("a")
    assert limiter.retry_after("a") > 0
    assert limiter.retry_after("b") == 0


def test_login_blocks_after_repeated_failures():
    email = f"throttle_{secrets.token_hex(4)}@example.com"
    make_user(email)
    for _ in range(5):
        assert call("POST", "/api/auth/login", body={
            "email": email, "password": "wrongpass"})[0] == 401
    status, data = call("POST", "/api/auth/login", body={
        "email": email, "password": "password123"})
    assert status == 429 and data["code"] == "rate_limited"
    assert data["retry_after"] > 0


def test_successful_login_resets_the_counter():
    email = f"reset_{secrets.token_hex(4)}@example.com"
    make_user(email)
    for _ in range(4):
        assert call("POST", "/api/auth/login", body={
            "email": email, "password": "wrongpass"})[0] == 401
    assert call("POST", "/api/auth/login", body={
        "email": email, "password": "password123"})[0] == 200
    for _ in range(4):
        assert call("POST", "/api/auth/login", body={
            "email": email, "password": "wrongpass"})[0] == 401


def test_address_window_blocks_spraying_across_accounts():
    ip = "203.0.113.7"

    def attempt(email):
        body = json.dumps({"email": email, "password": "wrongpass"}).encode()
        return api.handle("POST", "/api/auth/login", body=body, client_ip=ip)

    for index in range(20):
        assert attempt(f"spray{index}@example.com").status == 401
    response = attempt("spray-final@example.com")
    assert response.status == 429
    assert response.data["code"] == "rate_limited"
    # The same address is not blocked for another account's successful login
    # once its window clears; here we only assert the block is address-scoped.
    other = api.handle("POST", "/api/auth/login",
                       body=json.dumps({"email": "spray0@example.com",
                                        "password": "wrongpass"}).encode(),
                       client_ip="198.51.100.9")
    assert other.status == 401
