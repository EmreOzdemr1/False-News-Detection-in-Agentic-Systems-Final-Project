"""
Sliding-window rate limiter for Groq API calls.

Groq free-tier limits for llama-3.3-70b-versatile:
  - TPM:  6,000  (we use 5,000)
  - RPM:  30     (we use 25)
  - TPD:  100,000 (we use 90,000)
  - RPD:  1,000

Tracks TPM, RPM, and TPD to prevent 429s before they happen.
State is persisted to disk so Ctrl+C + restart doesn't lose the windows.
"""
import re
import json
import time
import threading
from collections import deque
from pathlib import Path

_STATE_FILE = Path(__file__).parent.parent / ".groq_limiter_state.json"

DAY = 86_400  # seconds in 24 hours


class _Limiter:
    """Sliding-window limiter tracking TPM, RPM, and TPD."""

    def __init__(self, tpm_limit: int = 5_000, rpm_limit: int = 25, tpd_limit: int = 90_000):
        self.tpm_limit = tpm_limit
        self.rpm_limit = rpm_limit
        self.tpd_limit = tpd_limit
        self._lock = threading.Lock()
        self._tokens: deque = deque()    # (timestamp, count) — kept for 24h (TPD window)
        self._requests: deque = deque()  # timestamp — kept for 60s (RPM window)
        self._load_state()

    def _load_state(self) -> None:
        try:
            state = json.loads(_STATE_FILE.read_text())
            now = time.time()
            # Keep tokens for 24h (needed for TPD tracking)
            self._tokens = deque(
                (ts, cnt) for ts, cnt in state.get("tokens", []) if now - ts < DAY
            )
            self._requests = deque(
                ts for ts in state.get("requests", []) if now - ts < 60
            )
        except Exception:
            pass

    def _save_state(self) -> None:
        try:
            _STATE_FILE.write_text(json.dumps({
                "tokens": list(self._tokens),
                "requests": list(self._requests),
            }))
        except Exception:
            pass

    def _prune(self, now: float) -> None:
        while self._tokens and now - self._tokens[0][0] >= DAY:
            self._tokens.popleft()
        while self._requests and now - self._requests[0] >= 60:
            self._requests.popleft()

    def _tpd_used(self) -> int:
        return sum(cnt for _, cnt in self._tokens)

    def _tpm_used(self, now: float) -> int:
        return sum(cnt for ts, cnt in self._tokens if now - ts < 60)

    def wait_if_needed(self, tokens: int) -> None:
        """Block until TPM, RPM, and TPD budgets are all available, then reserve an RPM slot."""
        while True:
            with self._lock:
                now = time.time()
                self._prune(now)

                tpm_used = self._tpm_used(now)
                tpd_used = self._tpd_used()
                rpm_used = len(self._requests)

                tpm_ok = tpm_used + tokens <= self.tpm_limit
                rpm_ok = rpm_used < self.rpm_limit
                tpd_ok = tpd_used + tokens <= self.tpd_limit

                if tpm_ok and rpm_ok and tpd_ok:
                    self._requests.append(now)
                    self._save_state()
                    return

                waits = []
                if not tpm_ok:
                    # Wait until oldest token in 60s window expires
                    minute_tokens = [(ts, cnt) for ts, cnt in self._tokens if now - ts < 60]
                    if minute_tokens:
                        w = (minute_tokens[0][0] + 60) - now + 1.0
                        waits.append(w)
                        print(f"  [RateLimiter] TPM {tpm_used}/{self.tpm_limit} — sleeping {w:.1f}s ...")
                if not rpm_ok:
                    w = (self._requests[0] + 60) - now + 1.0
                    waits.append(w)
                    print(f"  [RateLimiter] RPM {rpm_used}/{self.rpm_limit} — sleeping {w:.1f}s ...")
                if not tpd_ok:
                    # Wait until oldest token in 24h window expires
                    if self._tokens:
                        w = (self._tokens[0][0] + DAY) - now + 1.0
                        waits.append(w)
                        print(f"  [RateLimiter] TPD {tpd_used}/{self.tpd_limit} — sleeping {w/60:.1f}m ...")

                wait_s = max(waits) if waits else 5.0

            time.sleep(max(1.0, wait_s))

    def add(self, tokens: int) -> None:
        """Record actual token usage after a successful API call."""
        with self._lock:
            self._tokens.append((time.time(), tokens))
            self._save_state()


# Singleton shared by all agents
limiter = _Limiter(tpm_limit=5_000, rpm_limit=25, tpd_limit=90_000)


def estimate_tokens(system_prompt: str, user_message: str, max_tokens: int) -> int:
    """Conservative token estimate before a Groq call (chars/4 + output budget)."""
    return int((len(system_prompt) + len(user_message)) / 4) + max_tokens


def parse_retry_after(err_str: str, default: float = 20.0) -> float:
    """
    Extract the suggested retry delay from a Groq 429 error message.

    Handles formats like:
      "Please try again in 8s."
      "Please try again in 8.5s."
      "Please try again in 3m42.047999999s."
    """
    m = re.search(r'try again in (?:(\d+)m)?(\d+(?:\.\d+)?)s', err_str, re.IGNORECASE)
    if m:
        minutes = int(m.group(1)) if m.group(1) else 0
        seconds = float(m.group(2))
        return minutes * 60 + seconds + 3.0
    return default
