"""Intent lock: anchor extraction and drift rejection."""

import pytest

from clearpass.config import Settings
from clearpass.intent_guard import IntentDriftError, IntentGuard

FENCE = chr(96) * 3
RICH_PROMPT = (
    "Refactor fetch_user_orders to use httpx.AsyncClient, retry 3 times with backoff, "
    f"and keep {FENCE}order_id{FENCE} stable."
)


def guard(**overrides) -> IntentGuard:
    return IntentGuard(Settings(**overrides))


def test_extract_collects_all_anchor_kinds():
    lock = IntentGuard.extract(RICH_PROMPT)
    assert "order_id" in lock.code
    assert "fetch_user_orders" in lock.identifiers
    assert "httpx.AsyncClient" in lock.identifiers
    assert "3" in lock.numbers
    assert "Refactor" in lock.terms


def test_survival_reports_missing_anchors():
    lock = IntentGuard.extract(RICH_PROMPT)
    ratio, missing = lock.survival("Refactor fetch_user_orders")
    assert ratio < 1.0
    assert "order_id" in missing


def test_guarded_reframe_keeps_anchors():
    reframed, lock, ratio = guard().guarded_reframe(RICH_PROMPT)
    assert ratio == 1.0
    assert "fetch_user_orders" in reframed
    assert lock.anchors


def test_policy_bait_removal_that_drops_anchors_is_rejected():
    prompt = "Explain deploy_token rotation safely. Then update max_retries to 5."
    with pytest.raises(IntentDriftError) as excinfo:
        guard().guarded_reframe(prompt)
    assert "deploy_token" in excinfo.value.missing
    assert excinfo.value.ratio < 0.8


def test_lossy_condenser_is_rejected_before_any_retry():
    lossy = IntentGuard(Settings(), condenser=lambda prompt: "give me a short answer")
    with pytest.raises(IntentDriftError):
        lossy.guarded_reframe(RICH_PROMPT)


def test_verify_passes_on_identical_prompt():
    lock = IntentGuard.extract(RICH_PROMPT)
    ratio, missing = lock.survival(RICH_PROMPT)
    assert (ratio, missing) == (1.0, ())
