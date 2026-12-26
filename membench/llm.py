"""Optional Chat Completions reader. Importing this module never sends a request."""

import ipaddress
import json
import math
import os
import re
from http.client import HTTPException
from typing import Optional
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


class _NoRedirects(HTTPRedirectHandler):
    """A redirect must never forward a bearer token or the benchmark prompt."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _endpoint(base_url: str) -> str:
    """Accept an API root, e.g. https://provider.example/v1."""
    try:
        url = urlsplit(base_url)
        host = url.hostname
        port = url.port  # Validate the range before constructing a request.
    except ValueError:
        raise ValueError("Invalid API base URL.") from None
    if (not host or port == 0 or url.username is not None
            or re.search(r"[\s\x00-\x1f\x7f?#\\]", base_url)):
        raise ValueError("Use an API base URL without credentials, query or fragment.")
    try:
        local = ipaddress.ip_address(host).is_loopback
    except ValueError:
        local = host == "localhost"
    if url.scheme != "https" and not (url.scheme == "http" and local):
        raise ValueError("Use HTTPS for the API base URL. HTTP is allowed only on loopback.")
    return base_url.rstrip("/") + "/chat/completions"


def _usage(raw) -> Optional[dict]:
    if isinstance(raw, dict):
        prompt = raw.get("prompt_tokens")
        completion = raw.get("completion_tokens")
        if all(type(n) is int and n >= 0 for n in (prompt, completion)):
            return {"input_tokens": prompt, "output_tokens": completion}
    return None


def complete(messages: list[dict], *, base_url: str, model: str,
             timeout: float = 60.0) -> tuple[str, Optional[dict]]:
    """Make one request and return raw text plus provider-reported token counts.

    The caller explicitly chooses the endpoint. No automatic retries or redirects.
    Errors omit provider bodies, URLs, authorization headers and message data.
    """
    endpoint = _endpoint(base_url)
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Specify a model for the LLM reader.")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Timeout must be positive and finite.")
    payload = json.dumps({"model": model, "messages": messages, "temperature": 0})
    headers = {"Content-Type": "application/json"}
    key = os.environ.get("MEMBENCH_API_KEY", "").strip()
    if key:
        headers["Authorization"] = "Bearer " + key

    # Direct connection so an HTTP proxy cannot capture a local server's token.
    opener = build_opener(ProxyHandler({}), _NoRedirects())
    try:
        request = Request(endpoint, data=payload.encode("utf-8"), headers=headers)
        with opener.open(request, timeout=timeout) as response:
            data = json.load(response)
    except HTTPError as error:
        error.close()
        raise RuntimeError(f"Chat API returned HTTP {error.code}.") from None
    except (OSError, HTTPException) as error:
        raise RuntimeError(f"Chat API request failed ({type(error).__name__}).") from None
    except (ValueError, RecursionError):
        raise RuntimeError("Invalid request configuration or non-JSON API response.") from None
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, TypeError, IndexError):
        raise RuntimeError("No message in the Chat API response.") from None
    if not isinstance(content, str):
        raise RuntimeError("Expected text in the Chat API message.")
    return content, _usage(data.get("usage"))


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate prediction key.")
        result[key] = value
    return result


def parse_prediction(content: str, fields: list[str]) -> dict:
    """Validate JSON shape only. The scorer checks factual and citation accuracy."""
    if not isinstance(content, str):
        raise ValueError("Expected a JSON prediction.")
    text = content.strip()
    fence = re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n[ \t]*```", text, re.I | re.S)
    try:
        obj = json.loads(fence.group(1) if fence else text, object_pairs_hook=_unique_keys)
    except (ValueError, RecursionError):
        raise ValueError("Expected a single JSON prediction with unique keys.") from None
    if not isinstance(obj, dict) or set(obj) != set(fields):
        raise ValueError("Prediction must contain exactly the requested fields.")
    for answer in obj.values():
        if not isinstance(answer, dict) or set(answer) != {"value", "evidence"}:
            raise ValueError("Each answer must contain value and evidence.")
        for item in answer.values():
            if item is not None and (not isinstance(item, str) or not item.strip()):
                raise ValueError("Values and evidence IDs must be non-empty strings or null.")
    return obj
