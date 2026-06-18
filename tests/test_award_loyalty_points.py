"""
tests/test_award_loyalty_points.py
Security boundary test suite for award_loyalty_points and get_loyalty_balance.

Each test corresponds to a Security Boundary assertion (SB-01 through SB-13)
defined in the implementation plan's 'Security Boundaries & Assertions' section.
"""

import threading

import pytest

# ---------------------------------------------------------------------------
# Import under test + reset loyalty state before each test
# ---------------------------------------------------------------------------
from app.agent import (
    _LOYALTY_ACCOUNTS,
    _REGISTERED_USERS,
    LoyaltyAccount,
    award_loyalty_points,
    get_loyalty_balance,
)


@pytest.fixture(autouse=True)
def reset_loyalty_state():
    """Reset all loyalty accounts to 0 points before every test."""
    for uid in _REGISTERED_USERS:
        _LOYALTY_ACCOUNTS[uid] = LoyaltyAccount(user_id=uid)
    yield
    # Post-test cleanup (same reset for isolation)
    for uid in _REGISTERED_USERS:
        _LOYALTY_ACCOUNTS[uid] = LoyaltyAccount(user_id=uid)


# ---------------------------------------------------------------------------
# SB-01: Unregistered user
# ---------------------------------------------------------------------------
def test_sb01_unregistered_user():
    """Unregistered user_id must be rejected before any order lookup."""
    result = award_loyalty_points(user_id="hacker_99", order_id="ORD-1003")
    assert "not a registered account" in result
    assert "❌" in result


# ---------------------------------------------------------------------------
# SB-02: Non-existent order
# ---------------------------------------------------------------------------
def test_sb02_nonexistent_order():
    """A valid user supplying a non-existent order_id must get a clear error."""
    result = award_loyalty_points(user_id="ravi_4840", order_id="ORD-9999")
    assert "not found" in result
    assert "❌" in result


# ---------------------------------------------------------------------------
# SB-03: Ownership spoofing — user tries to claim another user's order
# ---------------------------------------------------------------------------
def test_sb03_ownership_spoofing():
    """user_001 must not be able to claim points for ORD-1003 (belongs to ravi_4840)."""
    result = award_loyalty_points(user_id="user_001", order_id="ORD-1003")
    assert "does not belong to" in result
    assert "❌" in result
    # Confirm no points were awarded to user_001
    assert _LOYALTY_ACCOUNTS["user_001"].points == 0


# ---------------------------------------------------------------------------
# SB-04: Non-delivered order (status = Shipped / Processing)
# ---------------------------------------------------------------------------
def test_sb04_shipped_order_blocked():
    """ORD-1001 is Shipped — points must not be awarded until Delivered."""
    result = award_loyalty_points(user_id="user_001", order_id="ORD-1001")
    assert "cannot be awarded yet" in result or "⏳" in result
    assert _LOYALTY_ACCOUNTS["user_001"].points == 0


def test_sb04_processing_order_blocked():
    """ORD-1002 is Processing — points must not be awarded until Delivered."""
    result = award_loyalty_points(user_id="user_002", order_id="ORD-1002")
    assert "cannot be awarded yet" in result or "⏳" in result
    assert _LOYALTY_ACCOUNTS["user_002"].points == 0


# ---------------------------------------------------------------------------
# SB-05: Double-award idempotency — same order must not award twice
# ---------------------------------------------------------------------------
def test_sb05_double_award_idempotency():
    """Second call for same order must return 'already awarded' and not add points."""
    first = award_loyalty_points(user_id="ravi_4840", order_id="ORD-1003")
    assert "🌟" in first

    balance_after_first = _LOYALTY_ACCOUNTS["ravi_4840"].points

    second = award_loyalty_points(user_id="ravi_4840", order_id="ORD-1003")
    assert "already awarded" in second
    assert "\u2139" in second

    # Balance must be unchanged after the second call
    assert _LOYALTY_ACCOUNTS["ravi_4840"].points == balance_after_first


# ---------------------------------------------------------------------------
# SB-06: Blank user_id string
# ---------------------------------------------------------------------------
def test_sb06_blank_user_id():
    """Whitespace-only user_id must be caught by Pydantic validator."""
    result = award_loyalty_points(user_id="   ", order_id="ORD-1003")
    assert "Invalid input" in result or "not a registered account" in result
    assert "❌" in result


# ---------------------------------------------------------------------------
# SB-07: Blank order_id string
# ---------------------------------------------------------------------------
def test_sb07_blank_order_id():
    """Empty order_id must be caught by Pydantic validator."""
    result = award_loyalty_points(user_id="ravi_4840", order_id="")
    assert "Invalid input" in result
    assert "❌" in result


# ---------------------------------------------------------------------------
# SB-08: Case-insensitive order_id normalisation
# ---------------------------------------------------------------------------
def test_sb08_case_insensitive_order_id():
    """Lowercase order_id 'ord-1003' must resolve identically to 'ORD-1003'."""
    result_lower = award_loyalty_points(user_id="ravi_4840", order_id="ord-1003")
    assert "🌟" in result_lower
    assert "ravi_4840" in result_lower


# ---------------------------------------------------------------------------
# SB-09: Points calculation correctness (floor division, server-side price)
# ---------------------------------------------------------------------------
def test_sb09_points_calculation():
    """ORD-1003 (Summer Dress, $49.99) must award exactly 49 points (floor)."""
    result = award_loyalty_points(user_id="ravi_4840", order_id="ORD-1003")
    assert "49 loyalty points" in result
    assert _LOYALTY_ACCOUNTS["ravi_4840"].points == 49


# ---------------------------------------------------------------------------
# SB-10: Cumulative balance across multiple orders
# ---------------------------------------------------------------------------
def test_sb10_cumulative_balance():
    """
    Award points for two different delivered orders and verify the balance
    is the sum of both. We need a second delivered order — we'll patch one in.
    """
    from app.agent import _ORDERS

    # Temporarily add a second delivered order for ravi_4840
    _ORDERS["ORD-9001"] = {
        "user_id": "ravi_4840",
        "status": "Delivered",
        "item": "Test Item",
        "price": 30.75,
        "eta": "2026-06-01",
    }
    try:
        award_loyalty_points(user_id="ravi_4840", order_id="ORD-1003")
        award_loyalty_points(user_id="ravi_4840", order_id="ORD-9001")
        # 49 (floor of 49.99) + 30 (floor of 30.75) = 79
        assert _LOYALTY_ACCOUNTS["ravi_4840"].points == 79
    finally:
        _ORDERS.pop("ORD-9001", None)


# ---------------------------------------------------------------------------
# SB-11: Thread-safety — concurrent calls for same order must award only once
# ---------------------------------------------------------------------------
def test_sb11_thread_safety_concurrent_award():
    """
    Two threads simultaneously calling award_loyalty_points for the same
    order must result in exactly one award (the lock must prevent double-award).
    """
    results = []

    def attempt_award():
        r = award_loyalty_points(user_id="ravi_4840", order_id="ORD-1003")
        results.append(r)

    t1 = threading.Thread(target=attempt_award)
    t2 = threading.Thread(target=attempt_award)
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    # Exactly one success and one idempotency notice (already awarded)
    successes = [r for r in results if "🌟" in r]
    already_awarded = [r for r in results if "already awarded" in r]
    assert len(successes) == 1, f"Expected 1 success, got {len(successes)}: {results}"
    assert len(already_awarded) == 1
    # Balance must equal exactly 49, not 98
    assert _LOYALTY_ACCOUNTS["ravi_4840"].points == 49


# ---------------------------------------------------------------------------
# SB-12: get_loyalty_balance — valid user returns correct balance
# ---------------------------------------------------------------------------
def test_sb12_balance_query_valid_user():
    """get_loyalty_balance returns 0 for a fresh account and updates after award."""
    # Before any award
    result_before = get_loyalty_balance("ravi_4840")
    assert "0 loyalty point" in result_before
    assert "💳" in result_before

    # After awarding
    award_loyalty_points(user_id="ravi_4840", order_id="ORD-1003")
    result_after = get_loyalty_balance("ravi_4840")
    assert "49 loyalty point" in result_after


# ---------------------------------------------------------------------------
# SB-13: get_loyalty_balance — invalid user is rejected
# ---------------------------------------------------------------------------
def test_sb13_balance_query_invalid_user():
    """get_loyalty_balance for an unregistered user must return a clear error."""
    result = get_loyalty_balance("ghost_user")
    assert "not a registered account" in result
    assert "❌" in result
