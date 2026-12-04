"""llm_client — a reliable client for the chat API backed by mock_llm.py.

Provides call_llm(messages, temperature=0.0, max_tokens=300) which:
  * builds Authorization: Bearer … and Content-Type headers
  * builds the payload (model "openai/gpt-4o-mini", messages, temperature, max_tokens)
  * calls mock_llm.post(mock_llm.URL, headers=…, json=…) by default
  * returns the response text only on HTTP 200
  * retries on 429 only, at most 3 retries, waiting BASE_DELAY × 2**n seconds
    before retry number n (n = 0, 1, 2; BASE_DELAY = 0.05)
  * raises a clear error without retrying for 400, 401 and 404
  * notes when finish_reason is "length"

When the environment variable LLM_MODE=live is set, the same function uses
requests.post against the real URL with the key read from the environment
(LLM_API_KEY). No live call is made during project checks; the code never
contains a key.

Every function has a docstring.
"""
import os
import time

import mock_llm

BASE_DELAY = 0.05
MODEL = "openai/gpt-4o-mini"
MAX_RETRIES = 3

_retry_count = 0  # total number of 429 retries performed across all calls


def _live_request(url, headers, payload):
    """Send a request to a real hosted endpoint using requests."""
    import requests  # imported lazily so the offline path never needs it

    api_key = os.environ.get("LLM_API_KEY", "")
    # The environment key must win over the dummy offline header.
    live_headers = {
        k: v for k, v in (headers or {}).items()
        if k.lower() != "authorization"
    }
    live_headers.setdefault("Content-Type", "application/json")
    live_headers["Authorization"] = f"Bearer {api_key}"
    return requests.post(url, headers=live_headers, json=payload, timeout=60)


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Call the chat-completion API and return the assistant's message text.

    Parameters
    ----------
    messages : list[dict]
        List of {"role": ..., "content": ...} message dicts.
    temperature : float
        Sampling temperature (passed through to the API).
    max_tokens : int
        Maximum number of tokens to generate.

    Returns
    -------
    str
        The assistant's reply text (content of choices[0].message).

    Raises
    ------
    RuntimeError
        If the API returns a non-200 status that is not retryable (400, 401,
        404), or if all retries are exhausted on 429.
    """
    live_mode = os.environ.get("LLM_MODE", "").strip().lower() == "live"

    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    headers = {
        "Authorization": "Bearer dummy-offline-key",
        "Content-Type": "application/json",
    }
    url = mock_llm.URL

    global _retry_count

    if live_mode:
        # Real endpoint: key comes only from the environment, never hard-coded.
        return _live_call_with_retries(url, headers, payload)

    # Offline path via mock_llm
    attempt = 0
    while True:
        resp = mock_llm.post(url, headers=headers, json=payload)

        if resp.status_code == 200:
            body = resp.json()
            if body.get("choices", [{}])[0].get("finish_reason") == "length":
                print("[note] finish_reason is 'length': output may have been truncated.")
            return body["choices"][0]["message"]["content"]

        if resp.status_code == 429 and attempt < MAX_RETRIES:
            wait = BASE_DELAY * (2 ** attempt)
            time.sleep(wait)
            _retry_count += 1
            attempt += 1
            continue

        # Non-retryable: 400, 401, 404, or 429 after exhausting retries
        body = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
        msg = body.get("error", {}).get("message", str(resp.status_code))
        raise RuntimeError(
            f"LLM request failed with HTTP {resp.status_code}: {msg}"
        )


def _live_call_with_retries(url, headers, payload):
    """Same retry logic as the offline path, but against a real endpoint."""
    global _retry_count
    attempt = 0
    while True:
        resp = _live_request(url, headers, payload)
        if resp.status_code == 200:
            body = resp.json()
            if body.get("choices", [{}])[0].get("finish_reason") == "length":
                print("[note] finish_reason is 'length': output may have been truncated.")
            return body["choices"][0]["message"]["content"]
        if resp.status_code == 429 and attempt < MAX_RETRIES:
            wait = BASE_DELAY * (2 ** attempt)
            time.sleep(wait)
            _retry_count += 1
            attempt += 1
            continue
        raise RuntimeError(
            f"LLM request failed with HTTP {resp.status_code}: {resp.text[:200]}"
        )


def retry_count():
    """Return the total number of 429 retries performed so far."""
    return _retry_count


def reset_retry_count():
    """Reset the 429 retry counter."""
    global _retry_count
    _retry_count = 0
