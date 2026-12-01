"""The judge: the prompt, contradiction checks, vote routing, and the request settings."""

import json

import pytest
from pydantic import ValidationError

from conftest import FakeChat, answer
from retail_shelf_sight.judge import prompt, verdict
from retail_shelf_sight.judge.prompt import Verdict


def inputs(n_context=3, n_closeups=4):
    n = n_context + n_closeups
    return {
        "images": [f"/img/{k}.jpg" for k in range(n)],
        "times": [k * 0.5 for k in range(n)],
        "n_context": n_context,
        "n_closeups": n_closeups,
    }


# --- prompt ---


def test_messages_label_every_image_in_order():
    msgs = prompt.build_messages(inputs(), "reach")
    assert msgs[0]["role"] == "system"
    parts = msgs[1]["parts"]
    labels = [p["text"] for p in parts[1:] if "text" in p]
    images = [p["image"] for p in parts if "image" in p]
    assert images == inputs()["images"]
    assert len(labels) == len(images)
    assert all(labels[k].startswith(f"Image {k + 1} ") for k in range(len(labels)))
    assert ["wide view" in lab for lab in labels] == [True] * 3 + [False] * 4
    assert parts[1]["text"] == labels[0] and parts[2] == {"image": images[0]}  # each label sits just before its image


def test_store_description_goes_into_the_rules_only():
    assert "in a store." in prompt.build_messages(inputs(), "reach")[0]["content"]
    system = prompt.build_messages(inputs(), "reach", store="a pharmacy")[0]["content"]
    assert "in a pharmacy." in system and "{store}" not in system


@pytest.mark.parametrize("kind", sorted(prompt.EVENT_DESCRIPTION))
def test_every_clip_kind_has_a_description(kind):
    assert prompt.EVENT_DESCRIPTION[kind] in prompt.user_header(3, 4, kind)


def test_images_and_times_must_match():
    bad = inputs() | {"times": [0.0]}
    with pytest.raises(ValueError):
        prompt.build_messages(bad, "reach")


def test_strict_schema_has_no_refs_or_max_items():
    text = json.dumps(prompt.strict_schema(Verdict))
    assert "$ref" not in text and "$defs" not in text and "maxItems" not in text


def test_answer_fields_are_in_reasoning_order():
    order = list(Verdict.model_json_schema()["properties"])
    assert order.index("hand_visibility") < order.index("item_track") < order.index("item_destination")
    assert (
        order.index("innocent_explanation")
        < order.index("evidence")
        < order.index("verdict")
        < order.index("concealment_probability")
    )


def test_answer_form_rejects_extra_fields_and_long_tracks():
    with pytest.raises(ValidationError):
        Verdict.model_validate(answer() | {"extra": 1})
    with pytest.raises(ValidationError):
        Verdict.model_validate(answer(item_track=[{"image": k, "item_location": "in_hand"} for k in range(9)]))


# --- consistency and routing ---


@pytest.mark.parametrize(
    "changes, ok",
    [
        ({}, True),
        ({"verdict": "concealment"}, False),  # item returned to shelf, yet "concealment"
        ({"item_destination": "own_bag"}, False),  # in own bag, yet "no concealment"
        ({"item_picked_up": False, "item_track": [], "item_destination": "no_item", "item_description": "none"}, True),
        ({"item_track": []}, False),  # picked up an item but tracked nothing
    ],
)
def test_contradictions_are_caught(changes, ok):
    assert verdict.consistent(Verdict.model_validate(answer() | changes)) is ok


def test_concealment_on_a_guess_is_inconsistent():
    assert not verdict.consistent(Verdict.model_validate(answer("concealment", hand_visibility="mostly_blocked")))


def votes(*kinds):
    return [Verdict.model_validate(answer(k)) for k in kinds]


@pytest.mark.parametrize(
    "kinds, route, score",
    [
        (["concealment"] * 3, "alert", 1.0),
        (["concealment", "concealment", "no_concealment"], "alert", 2 / 3),  # exactly at the threshold
        (["concealment", "no_concealment", "no_concealment"], "review_queue", 1 / 3),  # exactly at the threshold
        (["possible_concealment", "possible_concealment", "no_concealment"], "review_queue", 1 / 3),
        (["possible_concealment", "no_concealment", "no_concealment"], "drop", 1 / 6),
        (["no_concealment"] * 3, "drop", 0.0),
    ],
)
def test_route(kinds, route, score):
    got = verdict.route(votes(*kinds))
    assert got[0] == route and got[1] == pytest.approx(score)


def test_inconsistent_concealment_counts_as_possible():
    bad = Verdict.model_validate(answer("concealment", item_picked_up=False, item_track=[], item_destination="no_item"))
    assert verdict.route([bad, bad, bad]) == ("review_queue", 0.5)


# --- judging a clip ---


def test_judge_asks_three_times_with_different_seeds_and_sums_cost():
    chat = FakeChat([answer("concealment"), answer("concealment"), answer()], cost=0.004)
    r = verdict.judge(inputs(), "reach", chat)
    assert len(chat.calls) == 3 and len({c["seed"] for c in chat.calls}) == 3
    assert r["route"] == "alert" and r["cost"] == pytest.approx(0.012)
    assert r["consistent"] == [True, True, True]


def test_unparseable_answer_is_kept_and_counted_as_possible():
    chat = FakeChat(["not json", "not json", "not json"])
    r = verdict.judge(inputs(), "reach", chat)
    assert r["route"] == "review_queue" and r["score"] == 0.5
    assert r["answers"][0] == {"invalid": "not json"}


def test_store_description_reaches_the_model():
    chat = FakeChat([answer()])
    verdict.judge(inputs(), "watch", chat, store="a pharmacy")
    assert "in a pharmacy." in chat.calls[0]["messages"][0]["content"]


@pytest.mark.parametrize(
    "providers, seed",
    [(["together"], False), (["deepinfra"], True), (["together", "deepinfra"], False), (["unknown"], False)],
)
def test_seed_is_sent_only_when_every_provider_supports_it(monkeypatch, providers, seed):
    seen = {}
    monkeypatch.setattr(verdict, "openrouter_chat", lambda **kw: seen.update(kw))
    verdict.judge_chat(providers)
    assert seen["send_seed"] is seed and seen["providers"] == providers
