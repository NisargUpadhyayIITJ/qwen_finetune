"""Helpers for normalizing router chat messages across train/eval/inference."""

from __future__ import annotations

import re

from typing import Any, Dict, Iterable, List, Optional


def content_to_text(content: Any) -> str:
    """Convert supported OpenAI-style content payloads into plain text."""
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
                continue
            if not isinstance(item, dict):
                raise TypeError(f"Unsupported content part type: {type(item).__name__}")

            item_type = item.get("type")
            if item_type == "text":
                parts.append(item.get("text", ""))
            elif item_type in {"image_url", "input_image", "video_url", "input_video"}:
                # Router training/inference is text-only. Ignore non-text parts safely.
                continue
            else:
                raise TypeError(f"Unsupported content part type: {item_type!r}")
        return "".join(parts)

    raise TypeError(f"Unsupported message content type: {type(content).__name__}")


def _normalize_content(content: Any) -> List[Dict[str, Any]]:
    """Convert content into the structured format expected by Qwen3.5 chat templates."""
    if isinstance(content, str):
        return [{"type": "text", "text": content}]

    if isinstance(content, list):
        normalized: List[Dict[str, Any]] = []
        for item in content:
            if isinstance(item, str):
                normalized.append({"type": "text", "text": item})
                continue
            if not isinstance(item, dict):
                raise TypeError(f"Unsupported content part type: {type(item).__name__}")

            item_type = item.get("type")
            if item_type == "text":
                normalized.append({"type": "text", "text": item.get("text", "")})
            elif item_type in {"image_url", "input_image", "video_url", "input_video"}:
                normalized.append(item)
            else:
                raise TypeError(f"Unsupported content part type: {item_type!r}")
        return normalized

    raise TypeError(f"Unsupported message content type: {type(content).__name__}")


def normalize_messages(
    messages: Iterable[Any],
    system_prompt: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Return a tokenizer-safe list of chat messages with structured content."""
    normalized: List[Dict[str, Any]] = []
    for idx, message in enumerate(messages):
        if not isinstance(message, dict):
            raise TypeError(f"Message {idx} is not a dict: {type(message).__name__}")

        role = message.get("role")
        if not isinstance(role, str):
            raise TypeError(f"Message {idx} has invalid role type: {type(role).__name__}")

        normalized.append({
            "role": role,
            "content": _normalize_content(message.get("content", "")),
        })

    if system_prompt is not None:
        system_message = {
            "role": "system",
            "content": _normalize_content(system_prompt),
        }
        if normalized and normalized[0]["role"] == "system":
            normalized[0] = system_message
        else:
            normalized.insert(0, system_message)
    return normalized


def get_first_user_text(messages: Iterable[Any]) -> str:
    """Extract the first user message as plain text for display."""
    for message in normalize_messages(messages):
        if message["role"] == "user":
            return content_to_text(message["content"])
    return ""


def get_system_text(messages: Iterable[Any]) -> str:
    """Extract the first system message as plain text for display or reuse."""
    for message in normalize_messages(messages):
        if message["role"] == "system":
            return content_to_text(message["content"])
    return ""


def get_message_text(message: Dict[str, Any]) -> str:
    """Extract plain text from a normalized message."""
    return content_to_text(message.get("content", ""))


def strip_thinking_markup(text: str) -> str:
    """Remove Qwen thinking tags inserted by chat templates or generation."""
    text = re.sub(r"<think>\s*</think>\s*", "", text, flags=re.DOTALL)
    text = re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL)
    return text


def render_chat_prompt(
    tokenizer: Any,
    messages: Iterable[Any],
    *,
    system_prompt: Optional[str] = None,
    add_generation_prompt: bool,
    enable_thinking: bool,
) -> str:
    """Render a chat prompt and strip any inserted thinking markup."""
    normalized = normalize_messages(messages, system_prompt=system_prompt)
    rendered = tokenizer.apply_chat_template(
        normalized,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=enable_thinking,
    )
    return strip_thinking_markup(rendered)


def tokenize_rendered_prompt(tokenizer: Any, prompt: str):
    """Tokenize a rendered text prompt via the underlying text tokenizer."""
    text_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    return text_tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=False,
    )
