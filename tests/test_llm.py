"""These tests use a small stand-in for Ollama, so they run without a model."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlsplit

import pytest

from gym_diary import llm
from gym_diary.llm import (
    ModelError,
    ModelUnavailable,
    TextTooLong,
    ask_json,
    ask_tools,
    embed_model_id,
    embed_notes,
    embed_question,
    installed_model_id,
)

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
            self.answer(*fake.replies[self.path])

        def answer(self, status, reply, *headers):
            data = reply if isinstance(reply, bytes) else json.dumps(reply).encode()
            self.send_response(status)
            for name, value in headers:
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):  # for the list of models, or if a redirect is followed
            fake.requests.append((self.path, None))
            self.answer(*fake.replies.get(self.path, (200, {"message": {"content": "{}"}})))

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


TOOLS = [{"type": "function", "function": {"name": "best_set", "parameters": {}}}]
CALL = {"function": {"name": "best_set", "arguments": {"lift": "squat"}}}


def tool_reply(calls, done="stop"):
    message = {"content": "", "thinking": SECRET, "tool_calls": calls}
    return (200, {"message": message, "done_reason": done})


@pytest.mark.parametrize("think", [True, False])
def test_tool_calls_are_returned_and_the_right_request_is_sent(ollama, think):
    ollama.replies["/api/chat"] = tool_reply([CALL, CALL])
    calls = ask_tools("Pick one.", "best squat?", TOOLS, think=think)
    assert calls == [("best_set", {"lift": "squat"})] * 2
    assert ollama.paths() == ["/api/show", "/api/chat"]
    assert ollama.chat_request() == {
        "model": llm.DEFAULT_MODEL,
        "messages": [
            {"role": "system", "content": "Pick one."},
            {"role": "user", "content": "best squat?"},
        ],
        "tools": TOOLS,
        "stream": False,
        "think": think,
        "options": {"temperature": 0, "seed": 0, "num_ctx": 8192, "num_predict": 2048},
    }


def test_thinking_is_on_by_default_for_tools(ollama):
    ollama.replies["/api/chat"] = tool_reply([CALL])
    ask_tools("Pick one.", "best squat?", TOOLS)
    assert ollama.chat_request()["think"] is True


@pytest.mark.parametrize("message", [{"content": SECRET}, {"content": "", "tool_calls": []}])
def test_a_reply_without_tool_calls_gives_an_empty_list(ollama, message):
    ollama.replies["/api/chat"] = (200, {"message": message, "done_reason": "stop"})
    assert ask_tools("Pick one.", "best squat?", TOOLS) == []


@pytest.mark.parametrize(
    "reply",
    [
        (500, {"error": SECRET}),
        (200, {"unexpected": SECRET}),
        (200, {"message": SECRET}),
        tool_reply(SECRET),
        tool_reply([SECRET]),
        tool_reply([{"function": SECRET}]),
        tool_reply([{"function": {"name": SECRET}}]),
        tool_reply([{"function": {"name": 5, "arguments": {}}}]),
        tool_reply([{"function": {"name": "best_set", "arguments": SECRET}}]),
        tool_reply([CALL], done="length"),
    ],
)
def test_bad_tool_replies_are_errors_that_never_show_private_text(ollama, reply, caplog, capfd):
    ollama.replies["/api/chat"] = reply
    with pytest.raises(ModelError) as error:
        ask_tools("Pick one.", SECRET, TOOLS)
    assert SECRET not in str(error.value)
    assert error.value.__cause__ is None
    assert error.value.__suppress_context__ or error.value.__context__ is None
    assert caplog.records == []
    assert capfd.readouterr() == ("", "")


def test_a_cloud_model_never_sees_a_question_for_tools(ollama):
    ollama.replies["/api/show"] = (200, {"remote_model": "x"})
    with pytest.raises(ModelError, match="cloud"):
        ask_tools("Pick one.", SECRET, TOOLS)
    assert ollama.paths() == ["/api/show"]


def test_a_question_that_is_too_long_for_tools_is_refused_before_sending(ollama):
    with pytest.raises(ModelError, match="too long"):
        ask_tools("Pick one.", "x" * (llm.MAX_TEXT_LENGTH + 1), TOOLS)
    assert ollama.requests == []


def vector(first, size=768):
    """A made-up vector that can be recognised by its first number."""
    return [first] + [0.5] * (size - 1)


def embed_reply(*vectors):
    return (200, {"embeddings": list(vectors)})


def test_notes_become_vectors_in_the_same_order(ollama):
    ollama.replies["/api/embed"] = embed_reply(vector(0.1), vector(0.2))
    assert embed_notes(["belt felt tight", "slept badly"]) == [vector(0.1), vector(0.2)]
    assert ollama.requests == [
        ("/api/show", {"model": "nomic-embed-text"}),
        (
            "/api/embed",
            {
                "model": "nomic-embed-text",
                "input": ["search_document: belt felt tight", "search_document: slept badly"],
                "truncate": False,  # otherwise Ollama silently cuts long notes
            },
        ),
    ]


def test_a_question_becomes_one_vector(ollama):
    ollama.replies["/api/embed"] = embed_reply(vector(0.3))
    assert embed_question("when was I tired?") == vector(0.3)
    path, body = ollama.requests[-1]
    assert path == "/api/embed"
    assert body["input"] == ["search_query: when was I tired?"]


def test_no_notes_need_no_model(ollama):
    assert embed_notes([]) == []
    assert ollama.requests == []


@pytest.mark.parametrize("info", [{"remote_host": "https://ollama.com:443"}, {"remote_model": "x"}])
@pytest.mark.parametrize("embed", [embed_question, lambda text: embed_notes([text])])
def test_cloud_models_never_see_text_to_embed(ollama, info, embed):
    ollama.replies["/api/show"] = (200, info)
    with pytest.raises(ModelError, match="cloud"):
        embed(SECRET)
    assert ollama.paths() == ["/api/show"]
    assert SECRET not in str(ollama.requests)


def test_embedding_model_not_installed(ollama):
    ollama.replies["/api/show"] = (404, {"error": "not found"})
    with pytest.raises(ModelUnavailable, match="ollama pull nomic-embed-text"):
        embed_question("tired")


BAD_EMBED_REPLIES = [
    (400, {"error": f"the input length exceeds the context length {SECRET}"}),
    (200, {"unexpected": SECRET}),
    (200, {"embeddings": SECRET}),
    (200, {"embeddings": None}),
    embed_reply(vector(0.1)),  # one vector for two notes
    embed_reply(vector(0.1), vector(0.2), vector(0.3)),
    embed_reply(vector(0.1), SECRET),
    embed_reply(vector(0.1), []),
    embed_reply(vector(0.1), vector(0.2, size=767)),
    embed_reply(vector(0.1), vector(0.2, size=769)),
    embed_reply(vector(0.1), vector(SECRET)),
    embed_reply(vector(0.1), vector(None)),
    embed_reply(vector(0.1), vector(True)),
    embed_reply(vector(0.1), vector(float("nan"))),
    embed_reply(vector(0.1), vector(float("inf"))),
    embed_reply(vector(0.1), [0.0] * 768),  # no direction, so it can't be compared
]


@pytest.mark.parametrize("reply", BAD_EMBED_REPLIES)
def test_bad_vectors_are_errors_that_never_show_private_text(ollama, reply, caplog, capfd):
    ollama.replies["/api/embed"] = reply
    with pytest.raises(ModelError) as error:
        embed_notes([SECRET, "slept badly"])
    assert SECRET not in str(error.value)
    assert error.value.__cause__ is None
    assert error.value.__suppress_context__ or error.value.__context__ is None
    assert caplog.records == []
    assert capfd.readouterr() == ("", "")


def test_text_that_is_too_long_has_its_own_error(ollama):
    # The exact reply of the real Ollama
    reply = {"error": "the input length exceeds the context length"}
    ollama.replies["/api/embed"] = (400, reply)
    with pytest.raises(TextTooLong, match="too long"):
        embed_notes(["slept badly"])


@pytest.mark.parametrize(
    "reply",
    [
        (400, {"error": "something else"}),
        (500, {"error": "the input length exceeds the context length"}),
        # The connection closes before the promised 999 bytes arrive
        (400, b"{", ("Content-Length", "999")),
    ],
)
def test_other_ollama_errors_are_not_called_too_long(ollama, reply):
    ollama.replies["/api/embed"] = reply
    with pytest.raises(ModelUnavailable, match=f"code {reply[0]}"):
        embed_notes(["slept badly"])


OTHER_MODELS = [
    {"name": "nomic-embed-text:v1", "digest": "aaa"},
    {"name": "someone/nomic-embed-text:latest", "digest": "bbb"},
]


def test_the_model_id_is_read_from_ollama(ollama):
    model = {"name": "nomic-embed-text:latest", "digest": "0a109f"}
    ollama.replies["/api/tags"] = (200, {"models": [*OTHER_MODELS, model]})
    assert embed_model_id() == "0a109f"
    assert ollama.requests == [("/api/tags", None)]


def test_the_model_id_is_missing_if_only_other_models_are_installed(ollama):
    ollama.replies["/api/tags"] = (200, {"models": OTHER_MODELS})
    with pytest.raises(ModelUnavailable, match="ollama pull nomic-embed-text"):
        embed_model_id()


@pytest.mark.parametrize(
    "reply",
    [
        (200, {}),
        (200, {"models": None}),
        (200, {"models": ["nomic-embed-text:latest"]}),
        (200, {"models": [{"name": "nomic-embed-text:latest"}]}),
        (200, {"models": [{"name": "nomic-embed-text:latest", "digest": 5}]}),
        (404, {}),
        (500, {}),
        (302, {}, ("Location", "/elsewhere")),
    ],
)
def test_a_bad_list_of_models_is_an_error(ollama, reply):
    ollama.replies["/api/tags"] = reply
    with pytest.raises(ModelError):
        embed_model_id()
    assert ollama.paths() == ["/api/tags"]


def test_proxy_settings_are_ignored_for_the_model_id(ollama, monkeypatch):
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    monkeypatch.delenv("no_proxy", raising=False)
    model = {"name": "nomic-embed-text:latest", "digest": "0a109f"}
    ollama.replies["/api/tags"] = (200, {"models": [model]})
    assert embed_model_id() == "0a109f"


def test_the_id_of_any_installed_model_can_be_read_by_its_exact_name(ollama):
    models = [{"name": "qwen3-vl:4b", "digest": "aaa"}, {"name": "qwen3-vl:8b", "digest": "bbb"}]
    ollama.replies["/api/tags"] = (200, {"models": models})
    assert installed_model_id("qwen3-vl:8b") == "bbb"
    with pytest.raises(ModelUnavailable, match="ollama pull qwen3-vl"):
        installed_model_id("qwen3-vl")
