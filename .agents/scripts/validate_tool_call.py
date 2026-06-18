#!/usr/bin/env python3
"""
.agents/scripts/validate_tool_call.py
PreToolUse validator for run_command executions.

This script is invoked by hooks.json before every run_command tool call.
It receives the full tool-call payload on stdin as JSON, inspects the
command being requested, and exits:
  0  → allow the command to proceed
  1  → block the command (the IDE treats non-zero as a veto)

Secure Coding Standard enforced (from .agents/CONTEXT.md §2):
  "No Shell Execution: Never use run_command or raw shell execution tools
  unless explicitly approved by hooks.json."

Approval logic:
  - Any command matching APPROVED_PREFIXES is allowed unconditionally.
  - Any command matching BLOCKED_PATTERNS is vetoed with an explanation.
  - Everything else is allowed (fail-open) but logged as WARN so it is
    visible in audit output.  Adjust to fail-closed by changing the
    default exit code to 1 if stricter enforcement is needed.
"""

from __future__ import annotations

import json
import re
import sys
from typing import Any

# ---------------------------------------------------------------------------
# Policy tables
# ---------------------------------------------------------------------------

# Commands that are always safe to run in this project.
APPROVED_PREFIXES: tuple[str, ...] = (
    "uv ",
    "uv\t",
    "agents-cli ",
    "agents-cli\t",
    "git ",
    "git\t",
    "pre-commit ",
    "ruff ",
    "python ",
    "python3 ",
    "pytest ",
    "semgrep ",
    "Get-",  # PowerShell read-only Get-* cmdlets
    "Write-Host",
    "cat ",
    "type ",  # Windows `type` (read file)
    "echo ",
)

# Patterns that are always blocked regardless of context.
BLOCKED_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\brm\s+-rf\b"),  # destructive delete
    re.compile(r"\bcurl\b.*\|\s*(bash|sh|python)"),  # curl-pipe-execute
    re.compile(r"\bwget\b.*\|\s*(bash|sh|python)"),  # wget-pipe-execute
    re.compile(r"\bchmod\s+[0-7]*7[0-7]*\b"),  # world-writable chmod
    re.compile(r"\bsudo\b"),  # privilege escalation
    re.compile(r"\bpowershell\b.*-[Ee]ncodedCommand"),  # obfuscated PS
    re.compile(r";\s*rm\b"),  # command-chain deletes
    re.compile(r"&&\s*rm\b"),  # command-chain deletes
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _log(level: str, message: str) -> None:
    """Write a structured log line to stderr (visible in IDE hook output)."""
    print(f"[validate_tool_call] {level}: {message}", file=sys.stderr)


def _extract_command(payload: dict[str, Any]) -> str | None:
    """
    Extract the command string from the tool-call payload.

    The IDE passes the tool input as:
      { "tool_name": "run_command", "tool_input": { "CommandLine": "...", ... } }
    """
    tool_input = payload.get("tool_input") or payload.get("input") or {}
    # CommandLine is the primary field; fall back to common alternatives.
    return (
        tool_input.get("CommandLine")
        or tool_input.get("command")
        or tool_input.get("cmd")
    )


# ---------------------------------------------------------------------------
# Main validation logic
# ---------------------------------------------------------------------------


def validate(payload: dict[str, Any]) -> tuple[int, str]:
    """
    Returns (exit_code, reason).
      exit_code 0 → allow
      exit_code 1 → block
    """
    command = _extract_command(payload)

    if not command:
        # Cannot inspect — log and allow (fail-open).
        return 0, "No CommandLine found in payload; allowing (fail-open)."

    command_stripped = command.strip()

    # 1. Check blocked patterns first (highest priority).
    for pattern in BLOCKED_PATTERNS:
        if pattern.search(command_stripped):
            return (
                1,
                f"BLOCKED — command matches dangerous pattern "
                f"'{pattern.pattern}': {command_stripped!r}",
            )

    # 2. Check approved prefixes.
    for prefix in APPROVED_PREFIXES:
        if command_stripped.startswith(prefix) or command_stripped == prefix.strip():
            return 0, f"APPROVED — matches prefix '{prefix.strip()}'"

    # 3. Default: allow but warn (fail-open).  Change to `return 1, ...`
    #    to switch to fail-closed enforcement.
    return (
        0,
        f"WARN — command not in approved list; allowing (fail-open): "
        f"{command_stripped!r}",
    )


def main() -> None:
    raw = sys.stdin.read()

    try:
        payload: dict[str, Any] = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError as exc:
        _log("ERROR", f"Failed to parse stdin as JSON: {exc}")
        # Cannot validate; fail-open so legitimate commands are not broken
        # by a malformed payload.
        sys.exit(0)

    exit_code, reason = validate(payload)

    level = "ALLOW" if exit_code == 0 else "BLOCK"
    _log(level, reason)

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
