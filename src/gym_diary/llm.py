"""Talk to a language model running on this computer through Ollama.

What the user types is private: it only goes to this computer, and nothing here logs it
or repeats it in an error message.

Check that it works with: python -m gym_diary.llm
"""

import json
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

# Qwen's thinking models ignore Ollama's think=false and can use up the whole answer
# thinking. Starting the answer with an empty thinking block makes them skip it.
SKIP_THINKING = "<think>\n\n</think>\n\n"


class ModelError(Exception):
    """The model could not give a usable answer. The message is safe to show and log."""


class ModelUnavailable(ModelError):
    """The model can't be asked at all, for example because Ollama is off."""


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

    reply = _post(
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


def _local_model_info(model: str) -> dict:
    """Return Ollama's details about a model, refusing models that run in the cloud."""
    info = _post("/api/show", {"model": model})
    if info.get("remote_host") or info.get("remote_model") or model.endswith((":cloud", "-cloud")):
        raise ModelError(f"{model} runs in the cloud, and the diary only uses local models")
    return info


def _post(path: str, body: dict) -> dict:
    request = Request(
        OLLAMA_URL + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    # Ignore proxy settings and redirects, so only this computer is ever contacted.
    opener = build_opener(ProxyHandler({}), _RefuseRedirects)
    # "from None" keeps the original error, which could hold private text, out of tracebacks.
    try:
        with opener.open(request, timeout=TIMEOUT_SECONDS) as response:
            reply = json.load(response)
    except HTTPError as exc:
        if exc.code == 404:
            model = body["model"]
            raise ModelUnavailable(f"{model} is not installed. Run: ollama pull {model}") from None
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
