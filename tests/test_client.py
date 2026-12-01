"""The OpenRouter connection, with the network replaced: what is sent, retries, and errors."""

import json

import pytest

from conftest import answer
from retail_shelf_sight.judge import client
from retail_shelf_sight.judge.prompt import Verdict


class Reply:
    def __init__(self, status: int, body: dict):
        self.status_code, self._body, self.text = status, body, json.dumps(body)

    def json(self):
        return self._body


def ok(content: str, cost: float = 0.003) -> Reply:
    return Reply(
        200,
        {
            "provider": "together",
            "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 900, "completion_tokens": 100, "cost": cost},
        },
    )


@pytest.fixture
def posts(monkeypatch):
    """Queue replies for httpx.post and record the request bodies."""
    sent, queue = [], []

    def post(url, headers, json, timeout):
        sent.append({"url": url, "headers": headers, "body": json})
        return queue.pop(0)

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    monkeypatch.setattr(client.httpx, "post", post)
    monkeypatch.setattr(client.time, "sleep", lambda s: None)
    return sent, queue


def messages(tmp_path):
    img = tmp_path / "a.jpg"
    img.write_bytes(b"\xff\xd8fake")
    return [
        {"role": "system", "content": "rules"},
        {"role": "user", "parts": [{"text": "Image 1"}, {"image": str(img)}]},
    ]


def test_request_is_restricted_to_zero_retention_providers(posts, tmp_path):
    sent, queue = posts
    queue.append(ok(json.dumps(answer())))
    text, usage = client.openrouter_chat(providers=["together"], send_seed=False)(messages(tmp_path), Verdict)
    body = sent[0]["body"]
    assert body["provider"] == {
        "order": ["together"],
        "allow_fallbacks": False,
        "zdr": True,
        "data_collection": "deny",
        "require_parameters": True,
    }
    assert "seed" not in body
    assert sent[0]["headers"]["Authorization"] == "Bearer sk-test"
    image_part = body["messages"][1]["content"][1]
    assert image_part["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert json.loads(text)["verdict"] == "no_concealment" and usage["cost"] == 0.003


def test_rate_limits_are_retried(posts, tmp_path):
    sent, queue = posts
    queue += [Reply(429, {"error": "busy"}), Reply(503, {"error": "busy"}), ok(json.dumps(answer()))]
    client.openrouter_chat()(messages(tmp_path), Verdict)
    assert len(sent) == 3


def test_invalid_answer_is_asked_again_with_another_seed(posts, tmp_path):
    sent, queue = posts
    queue += [ok('{"verdict": "cut off'), ok(json.dumps(answer()))]
    text, usage = client.openrouter_chat(send_seed=True)(messages(tmp_path), Verdict, seed=43)
    assert [s["body"]["seed"] for s in sent] == [43, 143]
    assert usage["retried"] and usage["cost"] == pytest.approx(0.006)
    Verdict.model_validate_json(text)


def test_client_errors_raise(posts, tmp_path):
    _, queue = posts
    queue.append(Reply(400, {"error": "bad request"}))
    with pytest.raises(RuntimeError, match="HTTP 400"):
        client.openrouter_chat()(messages(tmp_path), Verdict)


def test_error_in_body_raises(posts, tmp_path):
    _, queue = posts
    queue.append(Reply(200, {"error": {"message": "provider down"}}))
    with pytest.raises(RuntimeError, match="provider down"):
        client.openrouter_chat()(messages(tmp_path), Verdict)
