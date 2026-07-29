"""Whisper-timestamped helpers: logprob capture, confidence arms, word norm, graded align.

Shared by run_inference_WP / confidence_extraction_WP / MC_confidence_alignment.
"""
from __future__ import annotations

import functools
import math
import string
import sys

_PUNCT_STRIP = string.punctuation

SIM_SUB_THRESHOLD = 0.34
UNRELATED_SUB_COST = 2.2


def normalise_word(w: str) -> str:
    return w.lower().strip(_PUNCT_STRIP)


def install_logprob_capture() -> dict:
    """Monkey-patch round_confidence to attach token_logprobs to each word dict."""
    import importlib

    wtt = importlib.import_module("whisper_timestamped.transcribe")
    diag = {"calls": 0, "captured": 0}
    orig = wtt.round_confidence

    def patched(x):
        diag["calls"] += 1
        try:
            loc = sys._getframe(1).f_locals
            tw = loc.get("timestamped_word")
            wl = loc.get("word_logprobs")
            if tw is not None and wl is not None and len(wl) > 0:
                tw["token_logprobs"] = [
                    float(v) for v in wl.detach().cpu().reshape(-1).tolist()
                ]
                diag["captured"] += 1
        except Exception:
            pass
        return orig(x)

    wtt.round_confidence = patched
    return diag


def conf_arms(
    token_logprobs: list[float] | None,
) -> tuple[float | None, float | None, float | None]:
    """Return (conf_mean, conf_last, conf_first). conf_mean matches library confidence."""
    if not token_logprobs:
        return None, None, None
    mean = sum(token_logprobs) / len(token_logprobs)
    return (
        round(math.exp(mean), 6),
        round(math.exp(token_logprobs[-1]), 6),
        round(math.exp(token_logprobs[0]), 6),
    )


def char_levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a or not b:
        return max(len(a), len(b))
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def word_similarity(a: str, b: str) -> float:
    longest = max(len(a), len(b))
    if longest == 0:
        return 1.0
    return 1.0 - char_levenshtein(a, b) / longest


@functools.lru_cache(maxsize=1_000_000)
def graded_sub_cost(a: str, b: str) -> float:
    if a == b:
        return 0.0
    sim = word_similarity(a, b)
    return (1.0 - 0.5 * sim) if sim >= SIM_SUB_THRESHOLD else UNRELATED_SUB_COST


def align(
    ref_norms: list[str], hyp_norms: list[str], graded: bool = True
) -> dict[int, tuple[str, int | None]]:
    """Return {ref_idx: (op, hyp_idx|None)} for op in {match, sub, del}.

    graded=True: similarity-graded substitution costs (Fix 2).
    graded=False: legacy flat unit-cost Levenshtein.
    """
    m, n = len(ref_norms), len(hyp_norms)
    dp = [[0.0] * (n + 1) for _ in range(m + 1)]
    bt = [[""] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        dp[i][0] = float(i)
        bt[i][0] = "D"
    for j in range(1, n + 1):
        dp[0][j] = float(j)
        bt[0][j] = "I"
    for i in range(1, m + 1):
        rw = ref_norms[i - 1]
        for j in range(1, n + 1):
            hw = hyp_norms[j - 1]
            match = rw == hw
            if graded:
                sub = dp[i - 1][j - 1] + graded_sub_cost(rw, hw)
            else:
                sub = dp[i - 1][j - 1] + (0.0 if match else 1.0)
            dele = dp[i - 1][j] + 1.0
            ins = dp[i][j - 1] + 1.0
            best = min(sub, dele, ins)
            dp[i][j] = best
            if best == sub:
                bt[i][j] = "M" if match else "S"
            elif best == dele:
                bt[i][j] = "D"
            else:
                bt[i][j] = "I"
    mapping: dict[int, tuple[str, int | None]] = {}
    i, j = m, n
    while i > 0 or j > 0:
        op = bt[i][j]
        if op in {"M", "S"}:
            mapping[i - 1] = ("match" if op == "M" else "sub", j - 1)
            i -= 1
            j -= 1
        elif op == "D":
            mapping[i - 1] = ("del", None)
            i -= 1
        elif op == "I":
            j -= 1
        else:
            if i > 0:
                i -= 1
            elif j > 0:
                j -= 1
    return mapping
