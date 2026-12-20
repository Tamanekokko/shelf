"""Channel and ATEM tool-call parser for Muse-Glimmer models."""

from __future__ import annotations

from dataclasses import dataclass
import html
import json
import re
from typing import Any, Callable, Iterable, Optional


REASONING = "reasoning"
CONTENT = "content"
TOOL = "tool"

_RE_HEADER_TO = re.compile(r"(?:^|\s)to=([^\s<]+)")
_RE_INVOKE = re.compile(
    r'<atem:invoke\b[^>]*\bname=(["\'])(.*?)\1[^>]*>(.*?)</atem:invoke>',
    re.DOTALL,
)
_RE_PARAM = re.compile(
    r'<atem:parameter\b[^>]*\bname=(["\'])(.*?)\1[^>]*>(.*?)</atem:parameter>',
    re.DOTALL,
)


@dataclass(frozen=True)
class MuseDelta:
    kind: str  # "reasoning" | "content" | "tool"
    text: str = ""
    name: Optional[str] = None
    arguments: str = ""


def _valid_utf8_prefix_len(data: bytes) -> int:
    """Return length of the longest leading slice of ``data`` that is valid UTF-8
    or ends cleanly before an incomplete trailing multi-byte sequence.
    """
    n = len(data)
    if n == 0:
        return 0
    # Check up to last 3 bytes for an incomplete trailing sequence.
    cut = max(0, n - 3)
    for idx in range(n - 1, cut - 1, -1):
        b = data[idx]
        if b < 0x80:
            break
        if b >= 0xC0:
            # Leading byte of a multi-byte UTF-8 character
            if (b & 0xE0) == 0xC0:
                expected = 2
            elif (b & 0xF0) == 0xE0:
                expected = 3
            elif (b & 0xF8) == 0xF0:
                expected = 4
            else:
                expected = 1
            if idx + expected > n:
                return idx
            break
    return n


def _schema_types(prop: dict[str, Any] | None) -> set[str]:
    if not isinstance(prop, dict):
        return set()
    types: set[str] = set()
    t = prop.get("type")
    if isinstance(t, str):
        types.add(t)
    elif isinstance(t, list):
        types.update(x for x in t if isinstance(x, str))
    for key in ("anyOf", "oneOf"):
        variants = prop.get(key)
        if isinstance(variants, list):
            for v in variants:
                if isinstance(v, dict):
                    types.update(_schema_types(v))
    return types


def _coerce_param_value(raw: str, prop: dict[str, Any] | None) -> Any:
    types = _schema_types(prop)
    stripped = raw.strip()

    if types == {"string"}:
        return raw

    if "boolean" in types:
        low = stripped.lower()
        if low == "true":
            return True
        if low == "false":
            return False

    if "null" in types and stripped.lower() == "null":
        return None

    if "integer" in types:
        try:
            if stripped and (stripped[0] in "+-" or stripped[0].isdigit()):
                return int(stripped, 10)
        except ValueError:
            pass

    if "number" in types:
        try:
            val = float(stripped)
            if val.is_integer() and "." not in stripped and "e" not in stripped.lower():
                return int(stripped, 10)
            return val
        except ValueError:
            pass

    if "array" in types or "object" in types:
        if (stripped.startswith("{") and stripped.endswith("}")) or (
            stripped.startswith("[") and stripped.endswith("]")
        ):
            try:
                return json.loads(stripped)
            except Exception:
                pass

    if types and "string" in types:
        return raw

    if not types:
        low = stripped.lower()
        if low == "true":
            return True
        if low == "false":
            return False
        if low == "null":
            return None
        if (stripped.startswith("{") and stripped.endswith("}")) or (
            stripped.startswith("[") and stripped.endswith("]")
        ):
            try:
                return json.loads(stripped)
            except Exception:
                pass
        if re.fullmatch(r"-?(?:0|[1-9][0-9]*)", stripped):
            try:
                return int(stripped, 10)
            except ValueError:
                pass
        if re.fullmatch(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?", stripped):
            try:
                return float(stripped)
            except ValueError:
                pass

    return raw


def _tool_param_map(tools: list[dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    mapping: dict[str, dict[str, Any]] = {}
    if not tools:
        return mapping
    for entry in tools:
        if not isinstance(entry, dict):
            continue
        fn = entry.get("function") if "function" in entry else entry
        if not isinstance(fn, dict):
            continue
        name = fn.get("name")
        params = fn.get("parameters")
        if isinstance(name, str) and isinstance(params, dict):
            props = params.get("properties")
            if isinstance(props, dict):
                mapping[name] = props
    return mapping


def parse_atem_calls(
    text: str,
    tools: list[dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    """Parse ``<atem:function_calls>`` / ``<atem:invoke>`` blocks into OpenAI-style
    tool call dicts ``{"name": ..., "arguments": json_str}``.
    """
    if not text:
        return []
    param_map = _tool_param_map(tools)
    calls: list[dict[str, str]] = []
    for match in _RE_INVOKE.finditer(text):
        fn_name = html.unescape(match.group(2)).strip()
        body = match.group(3)
        props = param_map.get(fn_name, {})
        args: dict[str, Any] = {}
        for pmatch in _RE_PARAM.finditer(body):
            pname = html.unescape(pmatch.group(2))
            pval_raw = pmatch.group(3)
            prop_schema = props.get(pname) if isinstance(props, dict) else None
            args[pname] = _coerce_param_value(pval_raw, prop_schema)
        calls.append({
            "name": fn_name,
            "arguments": json.dumps(args, ensure_ascii=False),
        })
    return calls


class MuseGlimmerStreamParser:
    """Token-ID state machine that splits Muse-Glimmer channel segments into
    ``MuseDelta`` events for reasoning (``to=self``), user-facing content
    (``to=user`` / ``to=commentary``), and ATEM tool calls (``to=<fn>``).
    """

    def __init__(
        self,
        processor: Any,
        *,
        tools: list[dict[str, Any]] | None = None,
        token_bytes: Optional[Callable[[int], bytes]] = None,
    ) -> None:
        self._processor = processor
        self._tok = getattr(processor, "tokenizer", processor)
        self._tools = list(tools) if tools else []
        self._token_bytes = token_bytes

        def _tid(tok_str: str, fallback: int) -> int:
            try:
                tid = self._tok.convert_tokens_to_ids(tok_str)
                if isinstance(tid, int) and tid >= 0:
                    return tid
            except Exception:
                pass
            return fallback

        self._id_start = _tid("<|start|>", 200022)
        self._id_message = _tid("<|message|>", 200023)
        self._id_eom = _tid("<|eom|>", 200007)
        self._id_eot = _tid("<|eot|>", 200008)
        self._id_eof = _tid("<|end_of_text|>", 200001)
        self._end_ids = {self._id_eom, self._id_eot, self._id_eof}
        self._stop_ids = {self._id_eot, self._id_eof}
        self._ctrl_ids = self._end_ids | {self._id_start, self._id_message}

        # Prompt ends with `<|start|>assistant`, so generation starts in HEADER.
        self._state = "HEADER"
        self._header_ids: list[int] = []
        self._channel = CONTENT
        self._recipient = "user"

        # Streaming text state for reasoning/content segments
        self._pending_bytes = bytearray()
        self._seg_ids: list[int] = []
        self._seg_emitted = ""

        # Tool segment token buffer
        self._tool_ids: list[int] = []

        self.reasoning_tokens = 0
        self.consumed_tokens = 0
        self.has_tool_calls = False
        self.saw_stop = False

    def _decode_raw(self, ids: list[int]) -> str:
        if not ids:
            return ""
        return self._tok.decode(
            ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )

    def _start_segment(self) -> None:
        header = self._decode_raw(self._header_ids).strip()
        self._header_ids.clear()
        m = _RE_HEADER_TO.search(header)
        recipient = m.group(1).strip() if m else "user"
        self._recipient = recipient
        if recipient == "self":
            self._channel = REASONING
        elif recipient in ("user", "commentary", ""):
            self._channel = CONTENT
        else:
            self._channel = TOOL
        self._pending_bytes.clear()
        self._seg_ids.clear()
        self._seg_emitted = ""
        self._tool_ids.clear()
        self._state = "BODY"

    def _flush_text(self, *, final: bool) -> list[MuseDelta]:
        out: list[MuseDelta] = []
        if self._token_bytes is not None:
            if not self._pending_bytes:
                return out
            if final:
                text = bytes(self._pending_bytes).decode("utf-8", errors="replace")
                self._pending_bytes.clear()
            else:
                n = _valid_utf8_prefix_len(bytes(self._pending_bytes))
                if n <= 0:
                    return out
                text = bytes(self._pending_bytes[:n]).decode("utf-8", errors="replace")
                del self._pending_bytes[:n]
            if text:
                out.append(MuseDelta(self._channel, text=text))
            return out

        if not self._seg_ids:
            return out
        decoded = self._decode_raw(self._seg_ids)
        if not final:
            while decoded.endswith("\ufffd"):
                decoded = decoded[:-1]
        if len(decoded) > len(self._seg_emitted):
            delta = decoded[len(self._seg_emitted):]
            self._seg_emitted = decoded
            if delta:
                out.append(MuseDelta(self._channel, text=delta))
        return out

    def _finish_body(self) -> list[MuseDelta]:
        out: list[MuseDelta] = []
        if self._channel in (REASONING, CONTENT):
            out.extend(self._flush_text(final=True))
            self._pending_bytes.clear()
            self._seg_ids.clear()
            self._seg_emitted = ""
        elif self._channel == TOOL:
            raw = self._decode_raw(self._tool_ids)
            self._tool_ids.clear()
            calls = parse_atem_calls(raw, self._tools)
            if calls:
                self.has_tool_calls = True
                for call in calls:
                    out.append(MuseDelta(
                        TOOL,
                        name=call["name"],
                        arguments=call["arguments"],
                    ))
            elif raw.strip() and "<atem:" not in raw:
                out.append(MuseDelta(CONTENT, text=raw))
        return out

    def feed(self, token_ids: Iterable[int], *, stop_on_eos: bool = True) -> list[MuseDelta]:
        out: list[MuseDelta] = []
        for raw_tid in token_ids:
            if stop_on_eos and self.saw_stop:
                break
            tid = int(raw_tid)
            self.consumed_tokens += 1
            if self._state == "BETWEEN":
                if tid == self._id_start:
                    self._header_ids.clear()
                    self._state = "HEADER"
                elif tid in self._stop_ids:
                    if stop_on_eos:
                        self.saw_stop = True
                        break
                elif tid in self._end_ids or tid == self._id_message:
                    continue
                else:
                    # Fallback if `<|start|>` was omitted after `<|eom|>`
                    self._header_ids.clear()
                    self._header_ids.append(tid)
                    self._state = "HEADER"
                continue

            if self._state == "HEADER":
                if tid == self._id_message:
                    self._start_segment()
                elif tid == self._id_start:
                    self._header_ids.clear()
                elif tid in self._end_ids:
                    self._header_ids.clear()
                    self._state = "BETWEEN"
                    if stop_on_eos and tid in self._stop_ids:
                        self.saw_stop = True
                        break
                else:
                    self._header_ids.append(tid)
                continue

            # STATE == "BODY"
            if tid in self._end_ids:
                out.extend(self._finish_body())
                self._state = "BETWEEN"
                if stop_on_eos and tid in self._stop_ids:
                    self.saw_stop = True
                    break
            elif tid == self._id_start:
                out.extend(self._finish_body())
                self._header_ids.clear()
                self._state = "HEADER"
            elif tid == self._id_message:
                # Unexpected extra `<|message|>`; ignore cleanly.
                continue
            else:
                if self._channel == REASONING:
                    self.reasoning_tokens += 1
                if self._channel in (REASONING, CONTENT):
                    if self._token_bytes is not None:
                        b = self._token_bytes(tid)
                        if b:
                            self._pending_bytes.extend(b)
                            out.extend(self._flush_text(final=False))
                    else:
                        self._seg_ids.append(tid)
                        out.extend(self._flush_text(final=False))
                else:
                    self._tool_ids.append(tid)
        return out

    def finalize(self) -> list[MuseDelta]:
        if self._state == "BODY":
            out = self._finish_body()
            self._state = "BETWEEN"
            return out
        self._header_ids.clear()
        return []
