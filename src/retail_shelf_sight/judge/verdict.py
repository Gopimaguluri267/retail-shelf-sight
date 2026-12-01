"""Judging a clip: ask the model several times, check each answer for contradictions, and combine
the answers into a route: alert (staff are asked to go offer help), review queue, or drop. Answers
are sampled (temperature 1.0), so one answer varies from run to run; the route uses the share of
votes, not any single answer or its self-reported probability.
"""

import time
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

from .client import OPENROUTER_PROVIDERS, PROVIDER_SEED, Chat, openrouter_chat
from .prompt import STORE, Verdict, build_messages, strict_schema

EST_COST_PER_CLIP = (
    0.015  # USD for one clip's answers, a little above the 0.011 measured, so the daily budget isn't overshot
)

# Stand-in for an answer that never parsed: scored like an inconsistent one.
POSSIBLE = Verdict(
    carrying=["nothing"],
    hand_visibility="mostly_blocked",
    item_picked_up=False,
    item_track=[],
    item_description="none",
    item_destination="no_item",
    innocent_explanation="no valid answer",
    evidence="no valid answer",
    verdict="possible_concealment",
    concealment_probability=0.5,
)


CONCEALED = {"own_bag", "pocket_or_clothing", "pram"}
ALERT_AT = Fraction(2, 3)  # e.g. 2 of 3 votes concealment
REVIEW_AT = Fraction(1, 3)  # e.g. 1 of 3 votes concealment


def consistent(v: Verdict) -> bool:
    """Catch answers that contradict themselves. Log these and treat as possible_concealment."""
    if v.verdict == "concealment" and (not v.item_picked_up or v.item_destination not in CONCEALED):
        return False
    if v.verdict == "no_concealment" and v.item_destination in CONCEALED | {"disappeared_at_body_unclear"}:
        return False
    if v.verdict == "concealment" and v.hand_visibility == "mostly_blocked":
        return False  # "do not call it concealment on a guess": scored as possible
    if v.verdict == "possible_concealment" and v.item_destination in {"no_item", "still_in_hand", "returned_to_shelf"}:
        return False  # item accounted for, so "possible" contradicts its own definition (logged; score unchanged)
    if v.item_picked_up and not v.item_track:
        return False
    return True


def route(votes: list[Verdict]) -> tuple[str, float]:
    """Combine k sampled answers. Score = share of votes that are concealment (possible counts half).
    Contradictory answers count as possible (see consistent())."""
    # Exact fractions: with floats, 2/3 = 0.666... fails a ">= 0.67" test and 1/3 fails ">= 0.34".
    pts = {"concealment": Fraction(1), "possible_concealment": Fraction(1, 2), "no_concealment": Fraction(0)}
    score = sum(pts[v.verdict if consistent(v) else "possible_concealment"] for v in votes) / len(votes)
    if score >= ALERT_AT:
        return "alert", float(score)
    if score >= REVIEW_AT:
        return "review_queue", float(score)  # shown to staff in the review app, no alert sent
    return "drop", float(score)  # stored with its answers, not shown by default


# Request settings: NVIDIA's suggested sampling for this model (greedy decoding suits reasoning
# models poorly), bounded thinking, several answers per clip.
TEMPERATURE = 1.0
TOP_P = 0.95
REASONING_TOKENS = 4000
VOTES = 3
SEEDS = (42, 43, 44, 45, 46)


def judge_chat(providers: list[str] = OPENROUTER_PROVIDERS, flat_schema: bool = False) -> Chat:
    """The hosted model with the judge's sampling settings. A seed is sent only if every listed
    provider supports one (PROVIDER_SEED)."""
    return openrouter_chat(
        providers=providers,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        reasoning_tokens=REASONING_TOKENS,
        json_schema=strict_schema(Verdict) if flat_schema else None,
        send_seed=all(PROVIDER_SEED.get(p, False) for p in providers),
    )


def judge(inputs: dict, kind: str, chat: Chat, votes: int = VOTES, store: str = STORE) -> dict:
    """Ask `votes` times with different seeds, in parallel, and combine with route(). An answer that
    still fails the schema after the chat's own retry is kept as text and counted as possible_concealment."""
    messages = build_messages(inputs, kind, store)
    t0 = time.time()
    with ThreadPoolExecutor(votes) as pool:
        replies = list(pool.map(lambda seed: chat(messages, Verdict, seed=seed), SEEDS[:votes]))
    answers: list[Verdict | str] = []
    usage = [u for _, u in replies]
    for content, _ in replies:
        try:
            answers.append(Verdict.model_validate_json(content))
        except ValueError:
            answers.append(content)
    parsed = [a if isinstance(a, Verdict) else None for a in answers]
    decision, score = route([a if a is not None else POSSIBLE for a in parsed])
    return {
        "route": decision,
        "score": score,
        "answers": [
            a.model_dump() if a is not None else {"invalid": raw} for a, raw in zip(parsed, answers, strict=True)
        ],
        "consistent": [consistent(a) if a is not None else False for a in parsed],
        "seconds": round(time.time() - t0, 1),
        "cost": round(sum(u.get("cost", 0.0) for u in usage), 6),
        "input_tokens": sum(u["input_tokens"] for u in usage),
        "output_tokens": sum(u["output_tokens"] for u in usage),
        "usage": usage,
    }
