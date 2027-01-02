"""Talk to the models running on this computer through Ollama.

What the user types is private: it only goes to this computer, and nothing here logs it
or repeats it in an error message.

Check that it works with: python -m gym_diary.llm
"""

import json
import math
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from gym_diary.db import LIFTS

OLLAMA_URL = "http://127.0.0.1:11434"  # this computer, never a setting
DEFAULT_MODEL = "qwen3-vl:8b"
TIMEOUT_SECONDS = 120  # the first call also loads the model

MAX_TEXT_LENGTH = 4000
CONTEXT_TOKENS = 8192  # room for instructions, text and answer; Ollama silently cuts any excess
MAX_ANSWER_TOKENS = 1024
MAX_TOOL_TOKENS = 2048  # the model thinks before it picks a tool, which counts too

EMBED_MODEL = "nomic-embed-text"
VECTOR_LENGTH = 768  # how many numbers this model returns for each text
# The model expects each text to start with what it is.
NOTE_PREFIX = "search_document: "
QUESTION_PREFIX = "search_query: "

# Qwen's thinking models ignore Ollama's think=false and can use up the whole answer
# thinking. Starting the answer with an empty thinking block makes them skip it.
SKIP_THINKING = "<think>\n\n</think>\n\n"


class ModelError(Exception):
    """The model could not give a usable answer. The message is safe to show and log."""


class ModelUnavailable(ModelError):
    """The model can't be asked at all, for example because Ollama is off."""


class TextTooLong(ModelError):
    """The text doesn't fit in the model."""


class _RefuseRedirects(HTTPRedirectHandler):
    """Never follow a reply that points to another address."""

    def redirect_request(self, *args):
        return None  # urllib then raises HTTPError


def ask_json(instructions: str, text: str, schema: dict, model: str = DEFAULT_MODEL) -> dict:
    """Ask the model to read text and answer as JSON shaped like the schema.

    The shape is right but the values may be wrong, so callers must check them.
    """
    if len(text) > MAX_TEXT_LENGTH:
        raise ModelError(f"the text is too long (limit: {MAX_TEXT_LENGTH} characters)")

    messages = [
        {"role": "system", "content": instructions},
        {"role": "user", "content": text},
    ]
    if "thinking" in _local_model_info(model).get("capabilities", []):
        messages.append({"role": "assistant", "content": SKIP_THINKING})

    reply = _call(
        "/api/chat",
        {
            "model": model,
            "messages": messages,
            "format": schema,
            "stream": False,
            "think": False,
            "options": {
                "temperature": 0,
                "seed": 0,
                "num_ctx": CONTEXT_TOKENS,
                "num_predict": MAX_ANSWER_TOKENS,
            },
        },
    )
    if reply.get("done_reason") == "length":
        raise ModelError("the model's answer was too long and got cut off")
    try:
        answer = json.loads(reply["message"]["content"])
    except (KeyError, TypeError, ValueError):
        answer = None
    if not isinstance(answer, dict):
        raise ModelError("the model did not answer in the expected form")
    return answer


def ask_tools(
    instructions: str, text: str, tools: list[dict], think: bool = True, model: str = DEFAULT_MODEL
) -> list[tuple[str, dict]]:
    """Ask the model to pick from the tools. Returns each pick's name and arguments.

    The list is empty if it picked none. Names and arguments may be wrong, so callers must
    check them. With think=False this model still thinks. SKIP_THINKING isn't used here,
    because in a trial the model then wrote its pick as plain text, not as a tool call.
    """
    if len(text) > MAX_TEXT_LENGTH:
        raise ModelError(f"the text is too long (limit: {MAX_TEXT_LENGTH} characters)")
    _local_model_info(model)  # refuses a cloud model before any text is sent
    reply = _call(
        "/api/chat",
        {
            "model": model,
            "messages": [
                {"role": "system", "content": instructions},
                {"role": "user", "content": text},
            ],
            "tools": tools,
            "stream": False,
            "think": think,
            "options": {
                "temperature": 0,
                "seed": 0,
                "num_ctx": CONTEXT_TOKENS,
                "num_predict": MAX_TOOL_TOKENS,
            },
        },
    )
    if reply.get("done_reason") == "length":
        raise ModelError("the model's answer was too long and got cut off")
    try:
        calls = [call["function"] for call in reply["message"].get("tool_calls") or []]
        picks = [(call["name"], call["arguments"]) for call in calls]
    except (AttributeError, KeyError, TypeError):
        picks = None
    if picks is None or not all(
        isinstance(name, str) and isinstance(arguments, dict) for name, arguments in picks
    ):
        raise ModelError("the model did not pick a tool in the expected form")
    return picks


def embed_notes(notes: list[str]) -> list[list[float]]:
    """Turn each note into a vector: a list of numbers that stands for its meaning.

    The vectors come back in the same order as the notes. They are as private as the notes.
    """
    return _embed([NOTE_PREFIX + note for note in notes])


def embed_question(question: str) -> list[float]:
    """Turn a question into a vector that can be compared with the notes' vectors."""
    return _embed([QUESTION_PREFIX + question])[0]


def embed_model_id() -> str:
    """Return the ID of the installed embedding model. Another version has another ID."""
    return installed_model_id(f"{EMBED_MODEL}:latest")


def installed_model_id(name: str) -> str:
    """Return the ID of an installed model. The name must be exact, with the part after ":"."""
    models = _call("/api/tags").get("models")
    if not isinstance(models, list) or not all(isinstance(model, dict) for model in models):
        raise ModelError("Ollama sent an unexpected list of models")
    for model in models:
        if model.get("name") == name:
            if not isinstance(model.get("digest"), str):
                raise ModelError(f"Ollama did not give the ID of {name}")
            return model["digest"]
    raise ModelUnavailable(f"{name} is not installed. Run: ollama pull {name}")


def _embed(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    _local_model_info(EMBED_MODEL)  # refuses a cloud model before any text is sent
    # Without truncate=False, Ollama silently cuts text that is too long for the model.
    reply = _call("/api/embed", {"model": EMBED_MODEL, "input": texts, "truncate": False})
    vectors = reply.get("embeddings")
    if (
        not isinstance(vectors, list)
        or len(vectors) != len(texts)
        or not all(_is_vector(vector) for vector in vectors)
    ):
        raise ModelError("the model did not return one usable vector for each text")
    return vectors


def _is_vector(value) -> bool:
    return (
        isinstance(value, list)
        and len(value) == VECTOR_LENGTH
        and all(type(number) in (int, float) and math.isfinite(number) for number in value)
        and any(value)  # all zeros can't be compared with anything
    )


def _local_model_info(model: str) -> dict:
    """Return Ollama's details about a model, refusing models that run in the cloud."""
    info = _call("/api/show", {"model": model})
    if info.get("remote_host") or info.get("remote_model") or model.endswith((":cloud", "-cloud")):
        raise ModelError(f"{model} runs in the cloud, and the diary only uses local models")
    return info


def _call(path: str, body: dict | None = None) -> dict:
    """Send the body to Ollama, or only ask for the path if there is no body."""
    request = Request(
        OLLAMA_URL + path,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    # Ignore proxy settings and redirects, so only this computer is ever contacted.
    opener = build_opener(ProxyHandler({}), _RefuseRedirects)
    # "from None" keeps the original error, which could hold private text, out of tracebacks.
    try:
        with opener.open(request, timeout=TIMEOUT_SECONDS) as response:
            reply = json.load(response)
    except HTTPError as exc:
        if exc.code == 404 and body is not None:
            model = body["model"]
            raise ModelUnavailable(f"{model} is not installed. Run: ollama pull {model}") from None
        if exc.code == 400 and _says_too_long(exc):
            raise TextTooLong("the text is too long for the model") from None
        raise ModelUnavailable(f"Ollama reported an error (code {exc.code})") from None
    except TimeoutError:
        raise ModelError(f"the model did not answer within {TIMEOUT_SECONDS} seconds") from None
    except (OSError, HTTPException):
        raise ModelUnavailable("can't reach Ollama. Is it running? Start the Ollama app.") from None
    except ValueError:
        raise ModelError("Ollama sent a reply that isn't valid JSON") from None
    if not isinstance(reply, dict):
        raise ModelError("Ollama sent an unexpected reply")
    return reply


def _says_too_long(error: HTTPError) -> bool:
    try:
        return b"exceeds the context length" in error.read()
    except (OSError, HTTPException):
        return False


def _check() -> None:
    """Ask one made-up question and print the answer."""
    schema = {
        "type": "object",
        "properties": {
            "lift": {"type": "string", "enum": list(LIFTS)},
            "weight_kg": {"type": "number"},
            "reps": {"type": "integer"},
        },
        "required": ["lift", "weight_kg", "reps"],
    }
    text = "squatted 140 for 5, felt heavy"
    instructions = "Copy the lift, weight and reps from the training note. Weights are in kg."
    print(f"Asking {DEFAULT_MODEL} about a made-up note: {text!r}")
    print(ask_json(instructions, text, schema))


if __name__ == "__main__":
    try:
        _check()
    except ModelError as exc:
        raise SystemExit(f"Problem: {exc}") from None
