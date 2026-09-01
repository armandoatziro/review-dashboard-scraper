"""LLM-based sentiment and category classification for reviews.

Fallback chain: OpenRouter (Claude Haiku) → Groq (gpt-oss-20b)

Each provider retries transient failures (429/5xx/timeouts) with backoff, honouring
Retry-After. Auth/billing failures (401/402/403) are treated as terminal: the provider
is skipped for the rest of the run instead of failing once per batch.

Usage:
    # Normal mode (called by pipeline.py — classifies new unclassified reviews)
    from classifier import classify_pending

    # Backfill mode (run manually)
    python classifier.py --backfill
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from typing import Any, NamedTuple, Optional

import requests

import config
import supabase_client

logger = logging.getLogger(__name__)

# ── Prompt ────────────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """You are a product review classifier for an Amazon ecommerce analytics system.

Classify each review into exactly one sentiment and one primary category.

Sentiment values: positive, negative, neutral

Categories (pick the DOMINANT topic):
- Product Quality: performance, durability, defects, materials, safety
- Usability & Design: setup, ergonomics, aesthetics, sizing, fit
- Value: price vs. quality, worth it, overpriced, bargain
- Customer Service: support interactions, warranty, returns, response time
- Fulfillment: shipping speed, packaging damage, missing parts, wrong item
- Other: general praise/complaints that don't fit any category above

Rules:
- If category confidence < 0.60, use "Other"
- Return ONLY valid JSON — no markdown, no explanation

Return a JSON object containing a "results" array — one entry per review:
{
  "results": [
    {
      "review_id": <integer>,
      "sentiment": "positive|negative|neutral",
      "sentiment_confidence": <0.0-1.0>,
      "review_category": "<category name>",
      "category_confidence": <0.0-1.0>
    }
  ]
}"""


def _build_user_message(batch: list[dict[str, Any]]) -> str:
    lines = ["Classify these reviews:"]
    for r in batch:
        title = (r.get("title") or "").strip()
        body = (r.get("review_text") or "").strip()
        combined = f"{title}. {body}".strip(". ") or "(no text)"
        lines.append(f'\n[review_id: {r["id"]}]\n{combined[:600]}')
    return "\n".join(lines)


# Models — single source of truth so logs/errors name exactly what was called.
OPENROUTER_MODEL = "anthropic/claude-haiku-4.5"
GROQ_MODEL = "openai/gpt-oss-20b"


# ── Retry policy ──────────────────────────────────────────────────────────────

_REQUEST_TIMEOUT = 60          # seconds per HTTP request
_MAX_TOKENS = 4096             # generous — a 10-review batch plus any reasoning tokens
_MAX_ATTEMPTS = 3              # initial call + 2 retries
_BACKOFF_BASE = 2.0            # 2s, 4s … before jitter
_MAX_RETRY_WAIT = 30.0         # ceiling on any single wait, incl. a provider's Retry-After
_RETRY_BUDGET_SECONDS = 600.0  # run-wide ceiling on time spent sleeping between retries

# Transient — worth retrying.
_RETRY_STATUSES = {408, 409, 425, 429, 500, 502, 503, 504}
# Auth/billing — will not heal mid-run, so retrying only burns time.
_PERMANENT_STATUSES = {401, 402, 403}

# Providers that returned a _PERMANENT_STATUSES code this run → label: reason.
# Reset per classify_pending() call so a top-up is picked up on the next round.
_dead_providers: dict[str, str] = {}

# Seconds already spent sleeping between retries this run, against _RETRY_BUDGET_SECONDS.
_retry_spent = 0.0


def _reset_run_state() -> None:
    """Clear per-run provider state. Called at the top of classify_pending()."""
    global _retry_spent
    _dead_providers.clear()
    _retry_spent = 0.0


# ── Provider implementations ──────────────────────────────────────────────────

class _ProviderResult(NamedTuple):
    """Outcome of one provider call.

    permanent=True means auth/billing failed — the caller should stop calling this
    provider for the rest of the run rather than repeating the failure per batch.
    """
    content: Optional[str]
    error: Optional[str]
    permanent: bool = False


def _short_error(exc: Exception) -> str:
    """Stable, log-friendly reason for a network-level failure (used for aggregation)."""
    if isinstance(exc, requests.Timeout):
        return "timeout"
    if isinstance(exc, requests.ConnectionError):
        return "connection error"
    return type(exc).__name__


def _status_reason(resp: requests.Response) -> str:
    """Stable, log-friendly reason for an HTTP error (e.g. '429 Too Many Requests')."""
    return f"{resp.status_code} {(resp.reason or '').strip()}".strip()


def _response_detail(resp: requests.Response) -> str:
    """Extra detail from a provider's error body, if any (for logs only)."""
    try:
        data = resp.json()
        detail = (data.get("error") or {}).get("message") or data.get("message") or ""
    except Exception:
        detail = resp.text or ""
    return detail.strip()[:200]


def _retry_delay(resp: Optional[requests.Response], attempt: int) -> float:
    """Seconds to wait before the next attempt.

    Honours a provider's Retry-After header when it sends one, otherwise falls back
    to jittered exponential backoff. Always capped at _MAX_RETRY_WAIT so a single
    hostile header can't stall the run past the Action's job timeout.
    """
    if resp is not None:
        header = resp.headers.get("Retry-After")
        if header:
            try:
                return min(float(header), _MAX_RETRY_WAIT)
            except ValueError:
                pass  # HTTP-date form — fall through to backoff
    return min(_BACKOFF_BASE ** attempt + random.uniform(0, 0.5), _MAX_RETRY_WAIT)


def _sleep_for_retry(delay: float) -> bool:
    """Sleep `delay` if the run's retry budget allows. Returns False if it doesn't."""
    global _retry_spent
    if _retry_spent + delay > _RETRY_BUDGET_SECONDS:
        return False
    time.sleep(delay)
    _retry_spent += delay
    return True


def _post_chat(
    label: str,
    url: str,
    api_key: str,
    model: str,
    messages: list[dict],
    response_format: Optional[dict] = None,
) -> _ProviderResult:
    """POST an OpenAI-shaped chat completion, retrying transient failures."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0.1,
        "max_tokens": _MAX_TOKENS,
    }
    if response_format is not None:
        payload["response_format"] = response_format

    reason = "unknown error"

    for attempt in range(1, _MAX_ATTEMPTS + 1):
        try:
            resp = requests.post(
                url,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=_REQUEST_TIMEOUT,
            )
        except Exception as exc:  # timeout, DNS, connection reset …
            reason = _short_error(exc)
            if attempt < _MAX_ATTEMPTS and _sleep_for_retry(_retry_delay(None, attempt)):
                logger.warning("%s (%s) %s — retrying (attempt %d/%d)",
                               label, model, reason, attempt + 1, _MAX_ATTEMPTS)
                continue
            logger.warning("%s (%s) failed: %s", label, model, reason)
            return _ProviderResult(None, reason)

        if resp.status_code in _PERMANENT_STATUSES:
            reason = _status_reason(resp)
            detail = _response_detail(resp)
            logger.error(
                "%s (%s) failed with %s%s — skipping this provider for the rest of the run",
                label, model, reason, f" — {detail}" if detail else "",
            )
            return _ProviderResult(None, reason, permanent=True)

        if resp.status_code in _RETRY_STATUSES:
            reason = _status_reason(resp)
            if attempt < _MAX_ATTEMPTS:
                delay = _retry_delay(resp, attempt)
                if _sleep_for_retry(delay):
                    logger.warning("%s (%s) %s — retrying in %.1fs (attempt %d/%d)",
                                   label, model, reason, delay, attempt + 1, _MAX_ATTEMPTS)
                    continue
                logger.warning("%s (%s) %s — retry budget exhausted for this run",
                               label, model, reason)
                return _ProviderResult(None, reason)
            logger.warning("%s (%s) still failing after %d attempts: %s",
                           label, model, _MAX_ATTEMPTS, reason)
            return _ProviderResult(None, reason)

        if not resp.ok:
            reason = _status_reason(resp)
            detail = _response_detail(resp)
            logger.warning("%s (%s) failed: %s%s", label, model, reason,
                           f" — {detail}" if detail else "")
            return _ProviderResult(None, reason)

        try:
            return _ProviderResult(resp.json()["choices"][0]["message"]["content"], None)
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            reason = f"malformed response ({type(exc).__name__})"
            logger.warning("%s (%s): %s", label, model, reason)
            return _ProviderResult(None, reason)

    return _ProviderResult(None, reason)


def _call_openrouter(messages: list[dict]) -> _ProviderResult:
    if not config.OPENROUTER_API_KEY:
        return _ProviderResult(None, "OPENROUTER_API_KEY not configured", permanent=True)
    # No response_format: Anthropic models have no JSON mode, and OpenRouter's handling
    # of an unsupported parameter isn't worth risking on the primary provider. Claude
    # follows the prompt's JSON instruction reliably; _extract_results covers the rest.
    return _post_chat(
        "OpenRouter",
        "https://openrouter.ai/api/v1/chat/completions",
        config.OPENROUTER_API_KEY,
        OPENROUTER_MODEL,
        messages,
    )


def _call_groq(messages: list[dict]) -> _ProviderResult:
    if not config.GROQ_API_KEY:
        return _ProviderResult(None, "GROQ_API_KEY not configured", permanent=True)
    return _post_chat(
        "Groq",
        "https://api.groq.com/openai/v1/chat/completions",
        config.GROQ_API_KEY,
        GROQ_MODEL,
        messages,
        response_format={"type": "json_object"},
    )


# ── LLM dispatch ──────────────────────────────────────────────────────────────

def _extract_results(parsed: Any) -> Optional[list[dict[str, Any]]]:
    """Pull the results array out of a parsed response.

    Accepts the documented {"results": [...]} shape, a bare [...] array (what a
    provider ignoring response_format may still return), or any object carrying
    exactly one array.
    """
    if isinstance(parsed, list):
        return parsed
    if isinstance(parsed, dict):
        results = parsed.get("results")
        if isinstance(results, list):
            return results
        arrays = [v for v in parsed.values() if isinstance(v, list)]
        if len(arrays) == 1:
            return arrays[0]
    return None


def _llm_classify(
    batch: list[dict[str, Any]],
) -> tuple[Optional[list[dict[str, Any]]], dict[str, str]]:
    """Send batch to LLM, trying each provider in order.

    Returns (parsed_results, provider_errors). On success provider_errors is empty;
    on failure it maps each provider label → the reason it failed, so callers can
    report exactly what went wrong (e.g. {"OpenRouter": "402 Payment Required"}).
    """
    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": _build_user_message(batch)},
    ]

    provider_errors: dict[str, str] = {}

    for label, provider_fn in (("OpenRouter", _call_openrouter), ("Groq", _call_groq)):
        if label in _dead_providers:
            # Already failed on auth/billing this run. Skip the call, but keep recording
            # the error so the run summary still reflects every batch it affected.
            provider_errors[label] = _dead_providers[label]
            continue

        result = provider_fn(messages)
        if result.permanent:
            _dead_providers[label] = result.error or "unknown error"
        if result.content is None:
            provider_errors[label] = result.error or "unknown error"
            continue

        raw = result.content
        try:
            # Strip markdown code fences if present
            text = raw.strip()
            if text.startswith("```"):
                text = text.split("```")[1]
                if text.startswith("json"):
                    text = text[4:]
            parsed = json.loads(text.strip())
        except (json.JSONDecodeError, IndexError) as exc:
            provider_errors[label] = f"unparseable response ({type(exc).__name__})"
            logger.warning("%s returned an unparseable response: %s\nRaw: %s",
                           label, exc, raw[:200])
            continue

        results = _extract_results(parsed)
        if results is None:
            provider_errors[label] = "response had no results array"
            logger.warning("%s returned JSON with no results array\nRaw: %s", label, raw[:200])
            continue

        # Return any earlier-provider failures too: if the primary is down but a
        # fallback saved the batch, we still want that surfaced as an early warning
        # rather than hidden behind the success.
        return results, provider_errors

    logger.error(
        "All LLM providers failed for this batch — %s",
        ", ".join(f"{k}: {v}" for k, v in provider_errors.items()),
    )
    return None, provider_errors


# ── Batch processing ──────────────────────────────────────────────────────────

def _process_batch(batch: list[dict[str, Any]]) -> tuple[int, dict[str, str]]:
    """Classify a single batch and write results to Supabase.

    Returns (rows_updated, provider_errors). provider_errors is empty on success.
    """
    results, provider_errors = _llm_classify(batch)
    if not results:
        return 0, provider_errors

    id_map = {r["id"]: r for r in batch}
    updates: list[dict[str, Any]] = []

    for r in results:
        rid = r.get("review_id")
        if rid not in id_map:
            continue

        sentiment = r.get("sentiment", "neutral").lower()
        if sentiment not in config.SENTIMENTS:
            sentiment = "neutral"

        category = r.get("review_category", "Other")
        if category not in config.REVIEW_CATEGORIES:
            category = "Other"

        s_conf = float(r.get("sentiment_confidence", 0.5))
        c_conf = float(r.get("category_confidence", 0.5))

        # Downgrade low-confidence categories to Other
        if c_conf < config.CLASSIFY_MIN_CONFIDENCE:
            category = "Other"

        updates.append(
            {
                "id": rid,
                "sentiment": sentiment,
                "sentiment_confidence": round(s_conf, 4),
                "review_category": category,
                "category_confidence": round(c_conf, 4),
            }
        )

    # Pass through any provider failures even on success (a fallback may have covered them).
    return supabase_client.bulk_update_classifications(updates), provider_errors


def classify_pending(max_reviews: int = 500) -> dict[str, Any]:
    """Classify up to `max_reviews` unclassified reviews.

    Called by pipeline.py after each scrape run.
    Returns stats: {
        'found': int,              # reviews needing classification
        'classified': int,         # successfully classified
        'failed': int,             # found - classified
        'provider_errors': dict,   # "Provider: reason" → count, aggregated across batches
    }
    """
    _reset_run_state()

    reviews = supabase_client.get_unclassified_review_ids(limit=max_reviews)
    if not reviews:
        logger.info("No unclassified reviews found")
        return {"found": 0, "classified": 0, "failed": 0, "provider_errors": {}}

    logger.info("Classifying %d reviews…", len(reviews))
    classified = 0
    error_counts: dict[str, int] = {}

    for i in range(0, len(reviews), config.CLASSIFY_BATCH_SIZE):
        batch = reviews[i: i + config.CLASSIFY_BATCH_SIZE]
        n, provider_errors = _process_batch(batch)
        classified += n
        for label, reason in provider_errors.items():
            key = f"{label}: {reason}"
            error_counts[key] = error_counts.get(key, 0) + 1
        logger.info("Batch %d/%d: %d classified", i // config.CLASSIFY_BATCH_SIZE + 1,
                    (len(reviews) + config.CLASSIFY_BATCH_SIZE - 1) // config.CLASSIFY_BATCH_SIZE, n)
        # Small pause to avoid rate limits
        time.sleep(0.5)

    if error_counts:
        logger.error(
            "LLM provider errors this run — %s",
            "; ".join(f"{k} (×{v})" for k, v in error_counts.items()),
        )
    logger.info("Classification complete: %d/%d reviews classified", classified, len(reviews))
    return {
        "found": len(reviews),
        "classified": classified,
        "failed": len(reviews) - classified,
        "provider_errors": error_counts,
    }


# ── CLI backfill mode ─────────────────────────────────────────────────────────

def _run_backfill() -> None:
    total_unclassified = supabase_client.get_unclassified_review_count()
    logger.info("Backfill: %d unclassified reviews in DB", total_unclassified)

    if total_unclassified == 0:
        print("Nothing to backfill — all reviews are classified.")
        return

    print(f"Found {total_unclassified:,} unclassified reviews.")
    if total_unclassified > 50_000:
        ans = input(
            f"This is a large backfill ({total_unclassified:,} reviews). Continue? [y/N] "
        ).strip().lower()
        if ans != "y":
            print("Aborted.")
            return

    batch_size = 500
    total_classified = 0
    rounds = 0

    while True:
        stats = classify_pending(max_reviews=batch_size)
        if stats["found"] == 0:
            break
        total_classified += stats["classified"]
        rounds += 1
        logger.info("Round %d: %d classified (total so far: %d)", rounds, stats["classified"], total_classified)

    print(f"Backfill complete: {total_classified:,} reviews classified in {rounds} rounds.")


if __name__ == "__main__":
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="Review classifier")
    parser.add_argument("--backfill", action="store_true", help="Classify all unclassified reviews")
    args = parser.parse_args()

    if args.backfill:
        _run_backfill()
    else:
        stats = classify_pending()
        print(f"Classified {stats['classified']} of {stats['found']} pending reviews.")
