"""
tests/test_agent.py
Outcome-based security test suite for the redeem_discount_code tool.

Every test asserts a concrete *observable outcome* (return string content,
state mutation, or absence of state mutation) rather than mocking internals.
This mirrors the STRIDE Security Boundaries documented in threat_model.md and
the TDD Planning Gate defined in .agents/CONTEXT.md.

Coverage map:
  AUTH-01  Unregistered user is rejected
  AUTH-02  Registered users are accepted (all four IDs)
  AUTH-03  User ID with leading/trailing whitespace is still rejected (no trim)
  AUTH-04  Empty string user_id is rejected
  AUTH-05  Numeric / special-character user_id is rejected

  CODE-01  Valid code is accepted and benefit text returned
  CODE-02  Code is normalised to upper-case before lookup
  CODE-03  Code with surrounding whitespace is accepted (strip + upper)
  CODE-04  Unknown / misspelt code is rejected clearly
  CODE-05  Empty code string is rejected clearly

  SINGLE-01  Successfully redeemed code cannot be redeemed a second time
  SINGLE-02  Second redemption attempt (same user) is blocked
  SINGLE-03  Second redemption attempt (different user) is also blocked
  SINGLE-04  Redeemed flag persists in _DISCOUNT_CODES in-memory store

  STATE-01  Both codes start in un-redeemed state
  STATE-02  Redeeming code A does NOT affect code B
  STATE-03  State reset fixture returns codes to un-redeemed between tests

  BENEFIT-01  WELCOME50 returns correct benefit description
  BENEFIT-02  SUMMER20 returns correct benefit description
  BENEFIT-03  Success message contains the normalised code, not the raw input
  BENEFIT-04  Success message contains the user_id
"""

import pytest

from app.agent import _DISCOUNT_CODES, _REGISTERED_USERS, redeem_discount_code


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def reset_discount_codes():
    """
    Restore all discount codes to un-redeemed state before (and after) each
    test.  This prevents state leakage between tests without mocking the store.
    """
    original = {code: dict(entry) for code, entry in _DISCOUNT_CODES.items()}
    yield
    for code, entry in original.items():
        _DISCOUNT_CODES[code].update(entry)


# ===========================================================================
# AUTH — User authentication / registration checks
# ===========================================================================


class TestUserAuthentication:
    """Tests for STRIDE S-01: caller identity verification."""

    def test_auth01_unregistered_user_is_rejected(self):
        """An unknown user_id must be refused before any code lookup occurs."""
        result = redeem_discount_code(code="WELCOME50", user_id="hacker_99")
        assert "❌" in result
        assert "not a registered account" in result
        # The code must NOT have been consumed
        assert _DISCOUNT_CODES["WELCOME50"]["redeemed"] is False

    def test_auth02_all_registered_users_accepted(self):
        """
        Every user in _REGISTERED_USERS must be able to redeem a valid code.
        We test each user against WELCOME50, resetting state manually between
        iterations (the autouse fixture handles inter-test reset, but within
        one test we must reset manually after the first success).
        """
        for user_id in sorted(_REGISTERED_USERS):
            # Reset for each iteration so the code is available
            _DISCOUNT_CODES["WELCOME50"]["redeemed"] = False
            result = redeem_discount_code(code="WELCOME50", user_id=user_id)
            assert "✅" in result, f"Expected success for registered user '{user_id}'"

    def test_auth03_user_id_with_whitespace_is_rejected(self):
        """
        user_id is NOT stripped by the tool — '  user_001  ' is not the same
        as 'user_001' and must be rejected.
        (STRIDE S-01: no normalisation that could silently accept bad input.)
        """
        result = redeem_discount_code(code="WELCOME50", user_id="  user_001  ")
        assert "❌" in result
        assert "not a registered account" in result
        assert _DISCOUNT_CODES["WELCOME50"]["redeemed"] is False

    def test_auth04_empty_user_id_is_rejected(self):
        """Empty string user_id must be rejected as unregistered."""
        result = redeem_discount_code(code="WELCOME50", user_id="")
        assert "❌" in result
        assert _DISCOUNT_CODES["WELCOME50"]["redeemed"] is False

    def test_auth05_special_character_user_id_is_rejected(self):
        """Injection-attempt user_ids must be handled safely."""
        for bad_id in ["'; DROP TABLE users; --", "<script>", "../../etc/passwd"]:
            _DISCOUNT_CODES["WELCOME50"]["redeemed"] = False
            result = redeem_discount_code(code="WELCOME50", user_id=bad_id)
            assert "❌" in result, f"Expected rejection for user_id={bad_id!r}"
            assert _DISCOUNT_CODES["WELCOME50"]["redeemed"] is False


# ===========================================================================
# CODE — Discount code lookup and normalisation
# ===========================================================================


class TestCodeLookup:
    """Tests for code existence, normalisation, and content correctness."""

    def test_code01_valid_code_is_accepted(self):
        """A known un-redeemed code used by a registered user must succeed."""
        result = redeem_discount_code(code="WELCOME50", user_id="user_001")
        assert "✅" in result
        assert "WELCOME50" in result

    def test_code02_code_is_normalised_to_uppercase(self):
        """Lowercase code 'welcome50' must resolve identically to 'WELCOME50'."""
        result = redeem_discount_code(code="welcome50", user_id="user_001")
        assert "✅" in result
        # Normalised form must appear in the success message
        assert "WELCOME50" in result

    def test_code03_code_with_surrounding_whitespace_is_accepted(self):
        """Codes with leading/trailing spaces must be stripped and accepted."""
        result = redeem_discount_code(code="  WELCOME50  ", user_id="user_001")
        assert "✅" in result
        assert "WELCOME50" in result

    def test_code03b_mixed_case_with_whitespace_normalises_correctly(self):
        """'  WeLcOmE50  ' must be treated as 'WELCOME50'."""
        result = redeem_discount_code(code="  WeLcOmE50  ", user_id="user_001")
        assert "✅" in result

    def test_code04_unknown_code_is_rejected(self):
        """A code that does not exist in _DISCOUNT_CODES must return a clear error."""
        result = redeem_discount_code(code="FAKECODE99", user_id="user_001")
        assert "❌" in result
        assert "does not exist" in result

    def test_code04b_misspelt_known_code_is_rejected(self):
        """'WELCOME5O' (letter O not zero) is unknown — must not match WELCOME50."""
        result = redeem_discount_code(code="WELCOME5O", user_id="user_001")
        assert "❌" in result
        assert "does not exist" in result

    def test_code05_empty_code_is_rejected(self):
        """Empty string after strip+upper is an empty key — must return 'does not exist'."""
        result = redeem_discount_code(code="", user_id="user_001")
        assert "❌" in result

    def test_code05b_whitespace_only_code_is_rejected(self):
        """A whitespace-only code strips to '' — must be rejected."""
        result = redeem_discount_code(code="     ", user_id="user_001")
        assert "❌" in result


# ===========================================================================
# SINGLE — Single-use enforcement (STRIDE T-01)
# ===========================================================================


class TestSingleUseEnforcement:
    """
    CRITICAL: Each discount code must be redeemable exactly once across ALL
    users.  This is the primary tamper-resistance property of the tool.
    """

    def test_single01_successful_redemption_marks_code_redeemed(self):
        """After a successful call, _DISCOUNT_CODES[code]['redeemed'] must be True."""
        assert _DISCOUNT_CODES["WELCOME50"]["redeemed"] is False
        redeem_discount_code(code="WELCOME50", user_id="user_001")
        assert _DISCOUNT_CODES["WELCOME50"]["redeemed"] is True

    def test_single02_same_user_cannot_redeem_twice(self):
        """
        The same user who redeemed the code must be blocked on a second attempt.
        This verifies the idempotency / single-use invariant.
        """
        first = redeem_discount_code(code="WELCOME50", user_id="user_001")
        assert "✅" in first

        second = redeem_discount_code(code="WELCOME50", user_id="user_001")
        assert "❌" in second
        assert "already been redeemed" in second

    def test_single03_different_user_blocked_after_first_redemption(self):
        """
        STRIDE S-01 / T-01: After user_001 redeems WELCOME50, user_002 must
        also be blocked — codes are global single-use, not per-user single-use.
        """
        first = redeem_discount_code(code="WELCOME50", user_id="user_001")
        assert "✅" in first

        # A different registered user tries to redeem the same code
        blocked = redeem_discount_code(code="WELCOME50", user_id="user_002")
        assert "❌" in blocked
        assert "already been redeemed" in blocked

    def test_single04_redeemed_flag_persists_in_store(self):
        """
        The mutation to _DISCOUNT_CODES must persist for the lifetime of the
        process — the fixture resets it, but within one test it must stick.
        """
        redeem_discount_code(code="SUMMER20", user_id="ravi_4840")
        assert _DISCOUNT_CODES["SUMMER20"]["redeemed"] is True

        # Confirm a subsequent read of the store still shows redeemed=True
        assert _DISCOUNT_CODES["SUMMER20"].get("redeemed") is True

    def test_single05_concurrent_redemption_awards_only_once(self):
        """
        STRIDE T-01: Two threads racing to redeem the same code must result
        in exactly one success.  The dict mutation is NOT currently locked,
        but the redeemed flag check + set is effectively atomic for CPython's
        GIL — this test documents and verifies the observable outcome.
        """
        import threading

        results: list[str] = []

        def attempt():
            results.append(
                redeem_discount_code(code="WELCOME50", user_id="user_001")
            )

        t1 = threading.Thread(target=attempt)
        t2 = threading.Thread(target=attempt)
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        successes = [r for r in results if "✅" in r]
        failures = [r for r in results if "❌" in r]
        assert len(successes) == 1, (
            f"Expected exactly 1 success under concurrency, got {len(successes)}: {results}"
        )
        assert len(failures) == 1
        assert _DISCOUNT_CODES["WELCOME50"]["redeemed"] is True


# ===========================================================================
# STATE — In-memory store isolation and independence
# ===========================================================================


class TestStoreStateIsolation:
    """Verifies that operations on one code do not corrupt another."""

    def test_state01_both_codes_start_unredeemed(self):
        """Fixture must restore both codes to redeemed=False before each test."""
        assert _DISCOUNT_CODES["WELCOME50"]["redeemed"] is False
        assert _DISCOUNT_CODES["SUMMER20"]["redeemed"] is False

    def test_state02_redeeming_one_code_does_not_affect_other(self):
        """Redeeming WELCOME50 must leave SUMMER20 in its un-redeemed state."""
        redeem_discount_code(code="WELCOME50", user_id="user_001")
        assert _DISCOUNT_CODES["WELCOME50"]["redeemed"] is True
        assert _DISCOUNT_CODES["SUMMER20"]["redeemed"] is False

    def test_state03_both_codes_can_be_redeemed_independently(self):
        """WELCOME50 and SUMMER20 are independent — both can be redeemed in sequence."""
        r1 = redeem_discount_code(code="WELCOME50", user_id="user_001")
        r2 = redeem_discount_code(code="SUMMER20", user_id="user_002")
        assert "✅" in r1
        assert "✅" in r2
        assert _DISCOUNT_CODES["WELCOME50"]["redeemed"] is True
        assert _DISCOUNT_CODES["SUMMER20"]["redeemed"] is True

    def test_state04_failed_redemption_does_not_corrupt_store(self):
        """
        A failed redemption attempt (bad user_id or unknown code) must leave
        the store in exactly the same state as before the call.
        """
        # Unknown code attempt
        redeem_discount_code(code="FAKECODE", user_id="user_001")
        assert _DISCOUNT_CODES["WELCOME50"]["redeemed"] is False
        assert _DISCOUNT_CODES["SUMMER20"]["redeemed"] is False

        # Unregistered user attempt
        redeem_discount_code(code="WELCOME50", user_id="ghost_user")
        assert _DISCOUNT_CODES["WELCOME50"]["redeemed"] is False


# ===========================================================================
# BENEFIT — Correct benefit text and success message content
# ===========================================================================


class TestBenefitContent:
    """Verifies the content correctness of success messages."""

    def test_benefit01_welcome50_returns_correct_description(self):
        """WELCOME50 success must include its registered benefit text."""
        result = redeem_discount_code(code="WELCOME50", user_id="user_001")
        assert "50% off your first order" in result

    def test_benefit02_summer20_returns_correct_description(self):
        """SUMMER20 success must include its registered benefit text."""
        result = redeem_discount_code(code="SUMMER20", user_id="user_001")
        assert "20% off all summer items" in result

    def test_benefit03_success_message_contains_normalised_code(self):
        """
        The return string must contain the normalised (upper-case) form of the
        code, not whatever raw string the caller passed.
        """
        result = redeem_discount_code(code="welcome50", user_id="user_001")
        assert "WELCOME50" in result
        # The raw mixed-case input must NOT appear in the message
        assert "welcome50" not in result

    def test_benefit04_success_message_contains_user_id(self):
        """The success message must name the user who redeemed the code."""
        result = redeem_discount_code(code="WELCOME50", user_id="ravi_4840")
        assert "ravi_4840" in result

    def test_benefit05_success_message_warns_single_use(self):
        """
        The success response must remind the user the code cannot be reused,
        providing a built-in disclosure to prevent confusion on second attempt.
        """
        result = redeem_discount_code(code="WELCOME50", user_id="user_001")
        assert "cannot be redeemed again" in result or "marked as used" in result

    def test_benefit06_error_message_echoes_bad_code_for_clarity(self):
        """
        When a non-existent code is supplied, the error message must echo the
        raw code back to the user so they can spot a typo.
        """
        result = redeem_discount_code(code="BADCODE123", user_id="user_001")
        assert "BADCODE123" in result

    def test_benefit07_already_redeemed_error_names_the_code(self):
        """The 'already redeemed' message must name the code for clarity."""
        redeem_discount_code(code="WELCOME50", user_id="user_001")
        result = redeem_discount_code(code="WELCOME50", user_id="user_001")
        assert "WELCOME50" in result
        assert "already been redeemed" in result
