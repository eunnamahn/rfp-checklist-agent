"""LLM 공급자를 같은 모양으로 감싼다. 테스트에서는 ScriptedLLM으로 API 없이 돈다."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict


@dataclass
class LLMReply:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)


class LLM:
    """messages는 공급자 중립 형식: {"role": system|user|assistant|tool, ...}"""

    def chat(self, messages: list[dict], tools: list[dict], force_tool: bool = False) -> LLMReply:
        """force_tool=True면 글로만 답하지 못하고 도구 하나는 반드시 부르게 한다."""
        raise NotImplementedError


class ScriptedLLM(LLM):
    """정해 둔 순서대로 도구 호출을 내놓는다. 단위 테스트와 데모용."""

    def __init__(self, steps: list[list[tuple[str, dict]]]):
        self.steps = steps
        self.i = 0
        self.seen: list[list[dict]] = []

    def chat(self, messages, tools, force_tool=False):
        self.seen.append(messages)
        if self.i >= len(self.steps):
            return LLMReply(tool_calls=[ToolCall("end", "finish", {})])
        calls = [ToolCall(f"c{self.i}_{j}", n, a) for j, (n, a) in enumerate(self.steps[self.i])]
        self.i += 1
        return LLMReply(tool_calls=calls)


class OpenAIChat(LLM):
    """OpenAI 호환 API(tool calling). OPENAI_BASE_URL로 Ollama 같은 호환 서버도 쓸 수 있다."""

    def __init__(self, model: str | None = None):
        from openai import OpenAI

        self.client = OpenAI(base_url=os.getenv("OPENAI_BASE_URL") or None)
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    def chat(self, messages, tools, force_tool=False):
        oa_msgs = []
        for m in messages:
            if m["role"] == "assistant" and m.get("tool_calls"):
                oa_msgs.append({
                    "role": "assistant",
                    "content": m.get("content") or None,
                    "tool_calls": [
                        {"id": c["id"], "type": "function",
                         "function": {"name": c["name"], "arguments": json.dumps(c["args"], ensure_ascii=False)}}
                        for c in m["tool_calls"]
                    ],
                })
            elif m["role"] == "tool":
                oa_msgs.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
            else:
                oa_msgs.append({"role": m["role"], "content": m["content"]})
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=oa_msgs,
            tools=[{"type": "function", "function": t} for t in tools],
            tool_choice="required" if force_tool else "auto",
            temperature=0,
        )
        msg = resp.choices[0].message
        calls = [ToolCall(c.id, c.function.name, json.loads(c.function.arguments or "{}")) for c in (msg.tool_calls or [])]
        return LLMReply(text=msg.content or "", tool_calls=calls)


class AnthropicChat(LLM):
    def __init__(self, model: str | None = None):
        import anthropic

        self.client = anthropic.Anthropic()
        self.model = model or os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5")

    def chat(self, messages, tools, force_tool=False):
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        out = []
        for m in messages:
            if m["role"] == "system":
                continue
            if m["role"] == "assistant" and m.get("tool_calls"):
                content = ([{"type": "text", "text": m["content"]}] if m.get("content") else []) + [
                    {"type": "tool_use", "id": c["id"], "name": c["name"], "input": c["args"]} for c in m["tool_calls"]
                ]
                out.append({"role": "assistant", "content": content})
            elif m["role"] == "tool":
                block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}
                if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                    out[-1]["content"].append(block)
                else:
                    out.append({"role": "user", "content": [block]})
            else:
                out.append({"role": m["role"], "content": m["content"]})
        resp = self.client.messages.create(
            model=self.model, system=system, messages=out, max_tokens=int(os.getenv("LLM_MAX_TOKENS", "4096")),
            tool_choice={"type": "any"} if force_tool else {"type": "auto"},
            tools=[{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]} for t in tools],
        )
        text = "".join(b.text for b in resp.content if b.type == "text")
        calls = [ToolCall(b.id, b.name, b.input) for b in resp.content if b.type == "tool_use"]
        return LLMReply(text=text, tool_calls=calls)


def make_llm(provider: str | None = None) -> LLM:
    provider = (provider or os.getenv("LLM_PROVIDER", "openai")).lower()
    if provider == "openai":
        return OpenAIChat()
    if provider == "anthropic":
        return AnthropicChat()
    raise ValueError(f"알 수 없는 LLM_PROVIDER: {provider}")
