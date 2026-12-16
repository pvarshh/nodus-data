#!/usr/bin/env python3
"""Blind in-container LLM agent loop using ONLY the `harbor-tool` CLI.

Runs inside the built Harbor agent container (`environment/Dockerfile`) with zero
env_factory imports, zero oracle access, and zero hidden-state access. Communicates
with an OpenAI-compatible (`/chat/completions`) or Anthropic-compatible (`/messages`)
HTTP endpoint and executes all environment actions strictly through `harbor-tool`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

PROVIDER_DEFAULT_URLS: dict[str, str] = {
    "openai": "https://api.openai.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "anthropic": "https://api.anthropic.com/v1",
    "openai_compat": "",
}

PROVIDER_API_KEY_ENVS: dict[str, tuple[str, ...]] = {
    "openai": ("HARBOR_LLM_API_KEY", "OPENAI_API_KEY"),
    "openrouter": ("HARBOR_LLM_API_KEY", "OPENROUTER_API_KEY"),
    "anthropic": ("HARBOR_LLM_API_KEY", "ANTHROPIC_API_KEY"),
    "openai_compat": ("HARBOR_LLM_API_KEY", "OPENAI_API_KEY"),
}

_RETRYABLE_CODES = frozenset({408, 409, 429, 500, 502, 503, 504})


def _resolve_harbor_tool_cmd(explicit_bin: str = "") -> list[str]:
    candidate = (
        explicit_bin.strip()
        or os.environ.get("HARBOR_TOOL_BIN", "").strip()
        or shutil.which("harbor-tool")
        or ("/usr/local/bin/harbor-tool" if os.path.exists("/usr/local/bin/harbor-tool") else "")
    )
    if not candidate:
        raise RuntimeError("Could not locate harbor-tool binary inside agent container.")
    if candidate.endswith(".py"):
        return [sys.executable, candidate]
    return [candidate]


def _run_harbor_tool(
    base_cmd: list[str],
    args: list[str],
    *,
    timeout: float = 30.0,
) -> tuple[int, dict[str, Any]]:
    proc = subprocess.run(
        [*base_cmd, *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    raw = (proc.stdout or "").strip()
    if not raw:
        raw = (proc.stderr or "").strip()
    try:
        parsed = json.loads(raw) if raw else {"ok": False, "error": f"Empty output (rc={proc.returncode})"}
    except Exception:
        parsed = {"ok": False, "error": f"Non-JSON harbor-tool output (rc={proc.returncode}): {raw[:300]}"}
    if not isinstance(parsed, dict):
        parsed = {"ok": False, "error": f"Unexpected payload type: {type(parsed).__name__}"}
    return proc.returncode, parsed


def _resolve_api_key(provider: str, explicit_env: str = "") -> str:
    if explicit_env.strip():
        return os.environ.get(explicit_env.strip(), "").strip()
    for env_name in PROVIDER_API_KEY_ENVS.get(provider, ("HARBOR_LLM_API_KEY",)):
        val = os.environ.get(env_name, "").strip()
        if val:
            return val
    return ""


def _http_post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    *,
    timeout: float = 60.0,
    max_retries: int = 2,
) -> tuple[dict[str, Any], float]:
    body = json.dumps(payload, allow_nan=False).encode("utf-8")
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        t0 = time.monotonic()
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            elapsed = time.monotonic() - t0
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise RuntimeError(f"LLM endpoint returned non-object JSON: {type(data).__name__}")
            return data, elapsed
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:400]
            last_exc = RuntimeError(f"HTTP {exc.code} from {url}: {err_body}")
            if exc.code in _RETRYABLE_CODES and attempt < max_retries:
                time.sleep(0.5 * (attempt + 1))
                continue
            raise last_exc from exc
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries:
                time.sleep(0.5 * (attempt + 1))
                continue
            raise RuntimeError(f"LLM HTTP request failed: {exc}") from exc
    raise RuntimeError(f"LLM HTTP request failed: {last_exc}")


def _build_openai_tools(tool_specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    tools: list[dict[str, Any]] = []
    has_submit = False
    for spec in tool_specs:
        name = str(spec["name"])
        if name == "submit":
            has_submit = True
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": str(spec.get("description", "")),
                    "parameters": spec.get("input_schema") or {"type": "object", "properties": {}},
                },
            }
        )
    if not has_submit:
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "submit",
                    "description": "Finalize and submit the episode once all required actions are complete.",
                    "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
                },
            }
        )
    return tools


def _build_anthropic_tools(tool_specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    tools: list[dict[str, Any]] = []
    has_submit = False
    for spec in tool_specs:
        name = str(spec["name"])
        if name == "submit":
            has_submit = True
        tools.append(
            {
                "name": name,
                "description": str(spec.get("description", "")),
                "input_schema": spec.get("input_schema") or {"type": "object", "properties": {}},
            }
        )
    if not has_submit:
        tools.append(
            {
                "name": "submit",
                "description": "Finalize and submit the episode once all required actions are complete.",
                "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
            }
        )
    return tools


def _call_openai_compat(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    temperature: float,
    max_tokens: int,
    timeout: float,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, int], float]:
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    data, elapsed = _http_post_json(url, payload, headers, timeout=timeout)
    choices = data.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        raise RuntimeError(f"OpenAI response missing choices: {json.dumps(data)[:300]}")
    msg = choices[0].get("message") or {}
    assistant_msg: dict[str, Any] = {"role": "assistant", "content": msg.get("content") or ""}
    raw_calls = msg.get("tool_calls") or []
    if raw_calls:
        assistant_msg["tool_calls"] = raw_calls
    parsed_calls: list[dict[str, Any]] = []
    for idx, tc in enumerate(raw_calls):
        fn = tc.get("function") if isinstance(tc, dict) else {}
        parsed_calls.append(
            {
                "id": str(tc.get("id") or f"call_{idx}"),
                "name": str((fn or {}).get("name") or ""),
                "arguments": (fn or {}).get("arguments", "{}"),
            }
        )
    usage = data.get("usage") or {}
    pt = int(usage.get("prompt_tokens") or 0)
    ct = int(usage.get("completion_tokens") or 0)
    tt = int(usage.get("total_tokens") or (pt + ct))
    return assistant_msg, parsed_calls, {"prompt": pt, "completion": ct, "total": tt}, elapsed


def _call_anthropic(
    *,
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    temperature: float,
    max_tokens: int,
    timeout: float,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, int], float]:
    url = f"{base_url.rstrip('/')}/messages"
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "anthropic-version": "2023-06-01",
    }
    if api_key:
        headers["x-api-key"] = api_key
    payload = {
        "model": model,
        "system": system_prompt,
        "messages": messages,
        "tools": tools,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    data, elapsed = _http_post_json(url, payload, headers, timeout=timeout)
    content_blocks = data.get("content") or []
    assistant_msg = {"role": "assistant", "content": content_blocks}
    parsed_calls: list[dict[str, Any]] = []
    for idx, blk in enumerate(content_blocks):
        if isinstance(blk, dict) and blk.get("type") == "tool_use":
            parsed_calls.append(
                {
                    "id": str(blk.get("id") or f"toolu_{idx}"),
                    "name": str(blk.get("name") or ""),
                    "arguments": blk.get("input", {}),
                }
            )
    usage = data.get("usage") or {}
    pt = int(usage.get("input_tokens") or 0)
    ct = int(usage.get("output_tokens") or 0)
    return assistant_msg, parsed_calls, {"prompt": pt, "completion": ct, "total": pt + ct}, elapsed


def run_blind_agent_loop(
    *,
    provider: str,
    model: str,
    base_url: str,
    api_key: str,
    instruction: str,
    harbor_tool_bin: str = "",
    max_turns: int | None = None,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    timeout: float = 60.0,
) -> dict[str, Any]:
    t_start = time.monotonic()
    base_cmd = _resolve_harbor_tool_cmd(harbor_tool_bin)

    rc_health, health_data = _run_harbor_tool(base_cmd, ["health"])
    if rc_health != 0 or not health_data.get("ok"):
        raise RuntimeError(f"harbor-tool health failed (rc={rc_health}): {health_data}")

    rc_list, tools_data = _run_harbor_tool(base_cmd, ["list"])
    if rc_list != 0 or not tools_data.get("ok"):
        raise RuntimeError(f"harbor-tool list failed (rc={rc_list}): {tools_data}")
    tool_specs = list(tools_data.get("tools") or [])

    rc_state, state_data = _run_harbor_tool(base_cmd, ["state"])
    if rc_state != 0 or not state_data.get("ok"):
        raise RuntimeError(f"harbor-tool state failed (rc={rc_state}): {state_data}")

    daemon_max_steps = int(health_data.get("max_steps") or 30)
    effective_max_turns = max_turns if max_turns is not None else (daemon_max_steps + 4)

    system_prompt = (
        "You are an autonomous operations agent operating inside an isolated Harbor container. "
        "Solve the task strictly by invoking the declared tools and obeying all domain policies. "
        "Do not fabricate IDs, approvals, or audit evidence. Call `submit` once all required steps are complete."
    )
    user_prompt = (
        f"{instruction.strip()}\n\n"
        f"Current visible state:\n```json\n"
        f"{json.dumps(state_data.get('visible_state', {}), indent=2, sort_keys=True)}\n```\n"
    )

    is_anthropic = provider == "anthropic"
    formatted_tools = _build_anthropic_tools(tool_specs) if is_anthropic else _build_openai_tools(tool_specs)
    messages: list[dict[str, Any]] = (
        [{"role": "user", "content": user_prompt}]
        if is_anthropic
        else [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
    )

    llm_calls = 0
    tool_calls_count = 0
    tool_errors = 0
    malformed_tool_calls = 0
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    llm_latency_s = 0.0
    tool_sequence: list[str] = []
    done = bool(state_data.get("done", False))
    terminated = bool(state_data.get("terminated", False))
    truncated = bool(state_data.get("truncated", False))
    nudged = False
    api_error: str | None = None

    for _turn in range(effective_max_turns):
        if done:
            break
        try:
            if is_anthropic:
                assistant_msg, calls, usage, elapsed = _call_anthropic(
                    base_url=base_url,
                    api_key=api_key,
                    model=model,
                    system_prompt=system_prompt,
                    messages=messages,
                    tools=formatted_tools,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=timeout,
                )
            else:
                assistant_msg, calls, usage, elapsed = _call_openai_compat(
                    base_url=base_url,
                    api_key=api_key,
                    model=model,
                    messages=messages,
                    tools=formatted_tools,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=timeout,
                )
        except Exception as exc:
            api_error = str(exc)
            break

        llm_calls += 1
        llm_latency_s += elapsed
        prompt_tokens += usage["prompt"]
        completion_tokens += usage["completion"]
        total_tokens += usage["total"]
        messages.append(assistant_msg)

        if not calls:
            if not nudged:
                nudged = True
                messages.append(
                    {
                        "role": "user",
                        "content": "You did not invoke a tool. Call the next required tool or call `submit` to finish.",
                    }
                )
                continue
            break

        anthropic_results: list[dict[str, Any]] = []
        for tc in calls:
            if done:
                break
            tool_name = tc["name"]
            raw_args = tc["arguments"]
            call_id = tc["id"]

            if isinstance(raw_args, str):
                try:
                    parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                except Exception as exc:
                    malformed_tool_calls += 1
                    tool_errors += 1
                    err_payload = {"ok": False, "error": f"Malformed JSON tool arguments: {exc}"}
                    if is_anthropic:
                        anthropic_results.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": call_id,
                                "content": json.dumps(err_payload),
                                "is_error": True,
                            }
                        )
                    else:
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": call_id,
                                "content": json.dumps(err_payload),
                            }
                        )
                    continue
            elif isinstance(raw_args, dict):
                parsed_args = raw_args
            else:
                malformed_tool_calls += 1
                tool_errors += 1
                err_payload = {"ok": False, "error": "Tool arguments must be a JSON object."}
                if is_anthropic:
                    anthropic_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": call_id,
                            "content": json.dumps(err_payload),
                            "is_error": True,
                        }
                    )
                else:
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": json.dumps(err_payload),
                        }
                    )
                continue

            if not isinstance(parsed_args, dict):
                malformed_tool_calls += 1
                tool_errors += 1
                err_payload = {"ok": False, "error": "Tool arguments must decode to a JSON object."}
                if is_anthropic:
                    anthropic_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": call_id,
                            "content": json.dumps(err_payload),
                            "is_error": True,
                        }
                    )
                else:
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": json.dumps(err_payload),
                        }
                    )
                continue

            tool_calls_count += 1
            tool_sequence.append(tool_name)
            if tool_name == "submit":
                rc, resp = _run_harbor_tool(base_cmd, ["submit"])
            else:
                rc, resp = _run_harbor_tool(
                    base_cmd,
                    ["call", tool_name, json.dumps(parsed_args, allow_nan=False)],
                )

            if rc != 0 or resp.get("error") is not None:
                tool_errors += 1
            done = bool(resp.get("done", done))
            terminated = bool(resp.get("terminated", terminated))
            truncated = bool(resp.get("truncated", truncated))

            result_str = json.dumps(resp, sort_keys=True, allow_nan=False)
            if is_anthropic:
                anthropic_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": call_id,
                        "content": result_str,
                        "is_error": bool(rc != 0 or resp.get("error") is not None),
                    }
                )
            else:
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": result_str,
                    }
                )

        if is_anthropic and anthropic_results:
            messages.append({"role": "user", "content": anthropic_results})

    if not done:
        rc_sub, sub_resp = _run_harbor_tool(base_cmd, ["submit"])
        if rc_sub == 0:
            done = bool(sub_resp.get("done", True))
            terminated = bool(sub_resp.get("terminated", terminated))
            truncated = bool(sub_resp.get("truncated", truncated))

    return {
        "task_id": health_data.get("task_id"),
        "domain": health_data.get("domain"),
        "provider": provider,
        "model": model,
        "llm_calls": llm_calls,
        "tool_calls": tool_calls_count,
        "tool_errors": tool_errors,
        "malformed_tool_calls": malformed_tool_calls,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "latency_s": round(time.monotonic() - t_start, 4),
        "llm_latency_s": round(llm_latency_s, 4),
        "done": done,
        "terminated": terminated,
        "truncated": truncated,
        "api_error": api_error,
        "tool_sequence": tool_sequence,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Blind in-container Harbor LLM agent using only harbor-tool."
    )
    parser.add_argument(
        "--provider",
        choices=("openai", "openrouter", "anthropic", "openai_compat"),
        default=os.environ.get("HARBOR_LLM_PROVIDER", "openai"),
    )
    parser.add_argument("--model", default=os.environ.get("HARBOR_LLM_MODEL", "gpt-4o-mini"))
    parser.add_argument("--base-url", default=os.environ.get("HARBOR_LLM_BASE_URL", ""))
    parser.add_argument("--api-key-env", default=os.environ.get("HARBOR_LLM_API_KEY_ENV", ""))
    parser.add_argument(
        "--instruction-file",
        default=os.environ.get("HARBOR_INSTRUCTION_FILE", "/agent/instruction.md"),
    )
    parser.add_argument("--harbor-tool-bin", default="")
    parser.add_argument("--max-turns", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument(
        "--output-json",
        default=os.environ.get("HARBOR_AGENT_OUTPUT_JSON", "/agent_out/transcript.json"),
    )
    args = parser.parse_args(argv)

    base_url = (args.base_url or PROVIDER_DEFAULT_URLS.get(args.provider, "")).strip()
    if not base_url:
        print(f"Missing --base-url for provider {args.provider!r}", file=sys.stderr)
        return 2

    instr_path = Path(args.instruction_file)
    if not instr_path.is_file():
        print(f"Missing instruction file: {instr_path}", file=sys.stderr)
        return 2
    instruction = instr_path.read_text(encoding="utf-8")
    api_key = _resolve_api_key(args.provider, args.api_key_env)

    summary = run_blind_agent_loop(
        provider=args.provider,
        model=args.model,
        base_url=base_url,
        api_key=api_key,
        instruction=instruction,
        harbor_tool_bin=args.harbor_tool_bin,
        max_turns=args.max_turns,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
    )

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))
    return 0 if summary.get("api_error") is None else 1


if __name__ == "__main__":
    raise SystemExit(main())
