"""Force one invalid retention-brief reply to test the retry path.

The 15 real briefs in Part D all pass on the first attempt, so the retry
loop in copilot.build_brief() is never used by the normal run. This test
replaces call_llm() with a stub that returns bad JSON once and then a valid
brief. It checks that the second attempt really contains:

  * the rejected reply as an assistant message, and
  * a user message that starts with VALIDATION ERROR and repeats the facts.

Run after Parts B, C and D:
    python tests/test_copilot_retry.py
"""
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)

import copilot


class FakeCollection:
    """Minimal stand-in for the Chroma collection used by build_brief."""

    def query(self, query_texts, n_results):
        return {
            "metadatas": [[{"source": "retention_offers_policy.txt"}]],
            "documents": [[
                "A High risk subscriber with 3 or more failed recharges is "
                "offered an auto-renew setup call and a 7 day grace extension."
            ]],
        }


def main():
    subscriber_id = "TP00798"  # High risk, 3 failed recharges in the last 6 months
    calls = []

    valid_reply = json.dumps({
        "subscriber_id": subscriber_id,
        "risk_band": "High",
        "recommended_action": "Offer an auto-renew setup call and a 7 day grace extension.",
        "policy_source": "retention_offers_policy.txt",
    })

    def fake_call_llm(messages, temperature=0.0, max_tokens=300):
        calls.append(messages)
        if len(calls) == 1:
            return "this is not a JSON object"
        return valid_reply

    original_call_llm = copilot.call_llm
    copilot.call_llm = fake_call_llm
    try:
        brief = copilot.build_brief(subscriber_id, collection=FakeCollection())
    finally:
        copilot.call_llm = original_call_llm

    assert len(calls) == 2, f"expected 2 attempts, got {len(calls)}"
    assert brief["attempts"] == 2, f"expected attempts=2, got {brief['attempts']}"
    assert brief["consistent"] is True, "the valid reply should pass consistency checks"

    first_messages = calls[0]
    assert "FACTS:" in first_messages[1]["content"]
    assert "POLICY CONTEXT:" in first_messages[1]["content"]

    retry_messages = calls[1]
    assert retry_messages[-2]["role"] == "assistant"
    assert retry_messages[-2]["content"] == "this is not a JSON object"
    assert retry_messages[-1]["role"] == "user"
    assert retry_messages[-1]["content"].startswith("VALIDATION ERROR:")
    assert "FACTS:" in retry_messages[-1]["content"]
    assert "POLICY CONTEXT:" in retry_messages[-1]["content"]

    print("Retry test passed: attempt 1 was rejected, attempt 2 sent the")
    print("rejected reply plus VALIDATION ERROR and produced a valid brief.")


if __name__ == "__main__":
    main()
