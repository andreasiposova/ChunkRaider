"""LLM utilities: image encoding and robust JSON calls to OpenAI."""

import io
import base64
import re
import json
from typing import Any, Dict, List, Optional
from PIL import Image
from openai import OpenAI
from .config import DEBUG_LOG, REASONING_EFFORT, TEXT_VERBOSITY
from tenacity import retry, stop_after_attempt, wait_exponential
import tiktoken


client = OpenAI()
def _responses_output_to_text(resp: Any) -> str:
    # Preferred shortcut
    text = getattr(resp, "output_text", None)
    if isinstance(text, str) and text.strip():
        return text
    # Try to convert to dict (SDK-dependent)
    data = None
    for attr in ("model_dump", "to_dict"):
        fn = getattr(resp, attr, None)
        if callable(fn):
            try:
                data = fn()
                break
            except Exception:
                pass
    if data is None:
        # Last resort: JSON dump method
        fn = getattr(resp, "model_dump_json", None)
        if callable(fn):
            try:
                import json as _json
                data = _json.loads(fn())
            except Exception:
                data = None
    if not isinstance(data, dict):
        return ""
    # Extract concatenated text from output items
    output_items = data.get("output") or []
    collected: List[str] = []
    for item in output_items:
        contents = item.get("content") or []
        for c in contents:
            ctype = c.get("type")
            if ctype in ("output_text", "text"):
                t = c.get("text")
                if isinstance(t, dict):
                    val = t.get("value")
                    if isinstance(val, str):
                        collected.append(val)
                elif isinstance(t, str):
                    collected.append(t)
    return "\n".join(collected).strip()
def estimate_chat_tokens(messages: List[Dict[str, Any]], model: str) -> int:
    try:
        enc = tiktoken.encoding_for_model(model)
    except Exception:
        enc = tiktoken.get_encoding("cl100k_base")
    tokens = 0
    for m in messages:
        # rough estimate: role + content
        tokens += 4
        content = m.get("content")
        if isinstance(content, str):
            tokens += len(enc.encode(content))
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict):
                    if part.get("type") == "text":
                        tokens += len(enc.encode(part.get("text") or ""))
                    # image_url parts are ignored for token calc here
        else:
            tokens += 0
    return tokens


def get_img_uri(img: Image.Image) -> str:
    """Encode a PIL image as a base64 data URI for vision input.

    Downscale large images to keep payload reasonable for the API.
    """
    try:
        max_width = 1200
        if img.width > max_width:
            ratio = max_width / float(img.width)
            new_h = int(img.height * ratio)
            img = img.resize((max_width, new_h))
    except Exception:
        pass
    buf = io.BytesIO()
    # Use PNG to preserve glyph fidelity (Hebrew/RTL) and avoid JPEG artifacts
    img.save(buf, format="PNG")
    mime = "image/png"
    raw = buf.getvalue()
    encoded = base64.b64encode(raw).decode("utf-8")
    return f"data:{mime};base64,{encoded}"


def safe_json_loads(text: str) -> Optional[Dict[str, Any]]:
    """Parse JSON from a possibly noisy model response (extract first JSON object)."""
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        try:
            return json.loads(match.group(0))
        except Exception:
            return None
    return None


@retry(reraise=True, stop=stop_after_attempt(4), wait=wait_exponential(multiplier=1, min=1, max=10))
def call_openai_json(messages: List[Dict[str, Any]], model: str, max_tokens: int = 1000) -> Dict[str, Any]:
    """Call OpenAI chat completions and parse the content as JSON with retries."""
    if DEBUG_LOG:
        try:
            import json as _json
            print(f"[DEBUG] Calling OpenAI model={model} max_tokens={max_tokens}")
            print("[DEBUG] Payload:", _json.dumps(messages, ensure_ascii=False)[:1200])
        except Exception:
            pass
    try:
        if model.startswith("gpt-5") and hasattr(client, "responses"):
            # Build Responses API input from chat-style messages.
            # - System messages -> instructions (string)
            # - User messages' content parts -> typed content: input_text / input_image
            system_instructions = ""
            user_parts: List[Dict[str, Any]] = []
            for m in messages:
                role = m.get("role")
                content_val = m.get("content")
                if role == "system":
                    if isinstance(content_val, str):
                        system_instructions += (("\n" if system_instructions else "") + content_val)
                elif role == "user":
                    if isinstance(content_val, list):
                        for part in content_val:
                            if not isinstance(part, dict):
                                continue
                            ptype = part.get("type")
                            if ptype == "text":
                                user_parts.append({"type": "input_text", "text": part.get("text") or ""})
                            elif ptype == "image_url":
                                img = part.get("image_url") or {}
                                url = img.get("url") or ""
                                user_parts.append({"type": "input_image", "image_url": url})
                    elif isinstance(content_val, str):
                        user_parts.append({"type": "input_text", "text": content_val})
            input_messages = [{"role": "user", "content": user_parts or [{"type": "input_text", "text": ""}]}]
            if DEBUG_LOG:
                try:
                    num_img = len([p for p in user_parts if p.get("type") == "input_image"])
                    num_txt = len([p for p in user_parts if p.get("type") == "input_text"])
                    print(f"[DEBUG] Responses payload parts: images={num_img}, texts={num_txt}")
                except Exception:
                    pass
            extra = {}
            if REASONING_EFFORT:
                extra["reasoning"] = {"effort": REASONING_EFFORT}
            if TEXT_VERBOSITY:
                extra["text"] = {"verbosity": TEXT_VERBOSITY}
            try:
                # Prefer Responses API without token cap; let model stream full JSON.
                resp = client.responses.create(
                    model=model,
                    input=input_messages,
                    instructions=(system_instructions or None),
                    **extra,
                )
                content = _responses_output_to_text(resp)
            except Exception as e2:
                # Fall back to gpt-4o-mini chat
                if DEBUG_LOG:
                    print("[DEBUG] Responses API failed -> fallback to gpt-4o-mini chat:", repr(e2))
                try:
                    fallback_model = "gpt-4o-mini"
                    resp = client.chat.completions.create(
                        model=fallback_model,
                        messages=messages,
                        max_tokens=max_tokens,
                        temperature=0,
                    )
                    content = resp.choices[0].message.content or ""
                    if DEBUG_LOG:
                        print("[DEBUG] Fallback to", fallback_model, "succeeded with chat.completions")
                except Exception as echat:
                    if DEBUG_LOG:
                        print("[DEBUG] Chat fallback failed:", repr(echat))
                    content = ""
        else:
            if model.startswith("gpt-5") and not hasattr(client, "responses"):
                # Fallback: SDK does not support Responses API. Use chat.completions.
                if DEBUG_LOG:
                    print("[DEBUG] SDK lacks responses API; falling back to chat.completions for", model)
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=0,
            )
            content = resp.choices[0].message.content or ""
    except Exception as e:
        if DEBUG_LOG:
            print("[DEBUG] OpenAI call failed:", repr(e))
        raise
    # For GPT-5 above, content is already set from output_text
    if DEBUG_LOG:
        try:
            import json as _json
            print("[DEBUG] Raw model content:", content[:1000])
            print("[DEBUG] Messages sent:", _json.dumps(messages, ensure_ascii=False)[:1200])
        except Exception:
            pass
    data = safe_json_loads(content)
    if data is None:
        raise ValueError("Model did not return valid JSON.")
    return data


