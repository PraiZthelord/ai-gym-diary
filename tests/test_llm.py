"""These tests use a small stand-in for Ollama, so they run without a model."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlsplit

import pytest

from gym_diary import llm
from gym_diary.llm import ModelError, ModelUnavailable, ask_json

SCHEMA = {"type": "object", "properties": {"reps": {"type": "integer"}}, "required": ["reps"]}
SECRET = "private words 12345"


class FakeOllama:
    def __init__(self):
        self.requests = []
        self.replies = {
            "/api/show": (200, {"capabilities": ["completion", "thinking"]}),
            "/api/chat": (200, {"message": {"content": '{"reps": 5}'}, "done_reason": "stop"}),
        }
        self.delay = 0

    def paths(self):
        return [path for path, _ in self.requests]

    def chat_request(self):
        [body] = [body for path, body in self.requests if path == "/api/chat"]
        return body


@pytest.fixture
def ollama(monkeypatch):
    fake = FakeOllama()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            fake.requests.append((self.path, body))
            time.sleep(fake.delay)
            status, reply, *headers = fake.replies[self.path]
            data = reply if isinstance(reply, bytes) else json.dumps(reply).encode()
            self.send_response(status)
            for name, value in headers:
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):  # only reached if a redirect is followed
            fake.requests.append((self.path, None))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"message": {"content": "{}"}}')

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    monkeypatch.setattr(llm, "OLLAMA_URL", f"http://127.0.0.1:{server.server_port}")
    yield fake
    server.shutdown()
    server.server_close()


def ask(text="5 reps", **kwargs):
    return ask_json("Read the reps.", text, SCHEMA, **kwargs)


def test_only_talks_to_this_computer():
    assert urlsplit(llm.OLLAMA_URL).hostname == "127.0.0.1"


def test_returns_the_answer_and_sends_the_right_request(ollama):
    assert ask("did 5 reps") == {"reps": 5}
    body = ollama.chat_request()
    assert body["model"] == llm.DEFAULT_MODEL
    assert body["format"] == SCHEMA
    assert body["stream"] is False
    assert body["think"] is False
    assert body["options"] == {
        "temperature": 0,
        "seed": 0,
        "num_ctx": 8192,
        "num_predict": 1024,
    }
    assert body["messages"][:2] == [
        {"role": "system", "content": "Read the reps."},
        {"role": "user", "content": "did 5 reps"},
    ]


def test_thinking_is_skipped_only_for_thinking_models(ollama):
    ask()
    assert ollama.chat_request()["messages"][-1] == {
        "role": "assistant",
        "content": "<think>\n\n</think>\n\n",  # the exact text the real model needs
    }
    ollama.requests.clear()
    ollama.replies["/api/show"] = (200, {"capabilities": ["completion"]})
    ask()
    assert ollama.chat_request()["messages"][-1]["role"] == "user"


def test_proxy_settings_are_ignored(ollama, monkeypatch):
    # Port 9 has no proxy, so the call would fail if this setting were used.
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    monkeypatch.delenv("no_proxy", raising=False)
    assert ask() == {"reps": 5}


@pytest.mark.parametrize(
    ("model", "info"),
    [
        ("big:cloud", {}),
        ("big:120b-cloud", {}),
        ("renamed", {"remote_host": "https://ollama.com:443"}),
        ("renamed", {"remote_model": "big:120b"}),
    ],
)
def test_cloud_models_never_see_the_text(ollama, model, info):
    ollama.replies["/api/show"] = (200, info)
    with pytest.raises(ModelError, match="cloud"):
        ask(SECRET, model=model)
    assert ollama.paths() == ["/api/show"]
    assert SECRET not in str(ollama.requests)


def test_ollama_not_running(monkeypatch):
    server = HTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    port = server.server_port
    server.server_close()  # nothing listens on this port now
    monkeypatch.setattr(llm, "OLLAMA_URL", f"http://127.0.0.1:{port}")
    with pytest.raises(ModelUnavailable, match="Is it running"):
        ask()


def test_model_not_installed(ollama):
    ollama.replies["/api/show"] = (404, {"error": "not found"})
    with pytest.raises(ModelUnavailable, match="ollama pull small:1b"):
        ask(model="small:1b")


def test_slow_model_times_out(ollama, monkeypatch):
    monkeypatch.setattr(llm, "TIMEOUT_SECONDS", 0.1)
    ollama.delay = 0.5
    with pytest.raises(ModelError, match="did not answer within") as error:
        ask()
    assert type(error.value) is ModelError  # one slow note must not stop a scoring run


def test_too_long_text_is_refused_before_sending(ollama):
    with pytest.raises(ModelError, match="too long"):
        ask("x" * (llm.MAX_TEXT_LENGTH + 1))
    assert ollama.requests == []
    assert ask("x" * llm.MAX_TEXT_LENGTH) == {"reps": 5}


@pytest.mark.parametrize("path", ["/api/show", "/api/chat"])
@pytest.mark.parametrize("code", [301, 302, 303, 307, 308])
def test_redirects_are_refused(ollama, path, code):
    ollama.replies[path] = (code, {}, ("Location", f"{llm.OLLAMA_URL}/elsewhere"))
    with pytest.raises(ModelUnavailable, match=f"code {code}"):
        ask()
    assert "/elsewhere" not in ollama.paths()


BAD_REPLIES = [
    (500, {"error": SECRET}),
    (200, b"not json " + SECRET.encode()),
    (200, [SECRET]),
    (200, {"unexpected": SECRET}),
    (200, {"message": {"content": SECRET}}),
    (200, {"message": {"content": ""}}),
    (200, {"message": {"content": json.dumps([SECRET])}}),
    (200, {"message": {"content": '{"reps": 5}'}, "done_reason": "length"}),
    # The connection closes before the promised 999 bytes arrive
    (200, b'{"message": "' + SECRET.encode(), ("Content-Length", "999")),
]


@pytest.mark.parametrize("reply", BAD_REPLIES)
def test_bad_replies_are_errors_that_never_show_private_text(ollama, reply, caplog, capfd):
    ollama.replies["/api/chat"] = reply
    with pytest.raises(ModelError) as error:
        ask(SECRET)
    assert SECRET not in str(error.value)
    # Neither way of linking an earlier error may show it in the traceback.
    assert error.value.__cause__ is None
    assert error.value.__suppress_context__ or error.value.__context__ is None
    assert caplog.records == []
    assert capfd.readouterr() == ("", "")
