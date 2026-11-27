"""Tool implementations and JSON schemas for the coding-agent benchmark.

Every tool is sandboxed to the task's repository copy; path arguments that
escape the root are rejected rather than silently clamped, so that a model
attempting traversal shows up as a tool error instead of a success.
"""

import os
import re
import subprocess
from pathlib import Path

PYTEST_TIMEOUT = 120

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List the files and subdirectories at a path inside the repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Repository-relative directory path. Use '.' for the root.",
                    }
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a UTF-8 text file from the repository and return its contents with line numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Repository-relative file path."}
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Overwrite a repository file with new contents. Creates the file if absent.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Repository-relative file path."},
                    "content": {"type": "string", "description": "Full new contents of the file."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep",
            "description": "Search repository file contents for a pattern.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Text or regular expression to search for.",
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["literal", "regex"],
                        "description": "Interpret the pattern as a literal string or a regular expression.",
                    },
                    "opts": {
                        "type": "object",
                        "description": "Search options.",
                        "properties": {
                            "case_sensitive": {"type": "boolean"},
                            "max_results": {"type": "integer", "minimum": 1, "maximum": 200},
                        },
                        "required": ["case_sensitive", "max_results"],
                    },
                },
                "required": ["pattern", "mode", "opts"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run the repository's pytest suite and return the summary output.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Declare the task complete and report the final answer. Call this exactly once, last.",
            "parameters": {
                "type": "object",
                "properties": {
                    "answer": {
                        "type": "string",
                        "description": "Final answer or summary of what was changed.",
                    }
                },
                "required": ["answer"],
            },
        },
    },
]

# Reject invented parameters at the schema layer. Without this, jsonschema
# accepts unknown keys and the tool function then raises TypeError, which
# misreports a model inventing a parameter as an internal harness error
# instead of the schema violation it actually is.
for _t in TOOL_SCHEMAS:
    _t["function"]["parameters"]["additionalProperties"] = False

TOOL_NAMES = {t["function"]["name"] for t in TOOL_SCHEMAS}
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "venv", ".venv"}


class ToolError(Exception):
    """Raised for a tool call that the sandbox refuses or cannot satisfy."""


def _resolve(root: Path, rel):
    if not isinstance(rel, str):
        raise ToolError("path must be a string, got " + type(rel).__name__)
    candidate = (root / rel.lstrip("/\\")).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError:
        raise ToolError("path " + repr(rel) + " escapes the repository root")
    return candidate


def list_dir(root: Path, path="."):
    target = _resolve(root, path)
    if not target.exists():
        raise ToolError("no such directory: " + str(path))
    if not target.is_dir():
        raise ToolError("not a directory: " + str(path))
    entries = []
    for child in sorted(target.iterdir()):
        if child.name in SKIP_DIRS:
            continue
        entries.append(child.name + "/" if child.is_dir() else child.name)
    return "\n".join(entries) if entries else "(empty directory)"


READ_FILE_MAX_LINES = 400


def read_file(root: Path, path=None):
    target = _resolve(root, path)
    if not target.exists():
        raise ToolError("no such file: " + str(path))
    if target.is_dir():
        raise ToolError(str(path) + " is a directory, not a file")
    lines = target.read_text(encoding="utf-8").splitlines()
    # Real file-reading tools paginate. Without a cap, one large file floods
    # the context window and the run fails for a reason unrelated to the
    # model's reasoning; the truncation notice points at grep instead.
    if len(lines) > READ_FILE_MAX_LINES:
        head = lines[:READ_FILE_MAX_LINES]
        numbered = "\n".join("%5d  %s" % (i, l) for i, l in enumerate(head, 1))
        return (
            numbered
            + "\n\n[truncated: showing lines 1-%d of %d. This file is too large "
              "to read in full; use grep to locate what you need.]"
              % (READ_FILE_MAX_LINES, len(lines))
        )
    numbered = "\n".join("%4d  %s" % (i, line) for i, line in enumerate(lines, 1))
    return numbered or "(empty file)"


def write_file(root: Path, path=None, content=None):
    target = _resolve(root, path)
    if content is None:
        raise ToolError("write_file requires 'content'")
    if not isinstance(content, str):
        raise ToolError("content must be a string, got " + type(content).__name__)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return "wrote %d bytes to %s" % (len(content), path)


def grep(root: Path, pattern=None, mode="literal", opts=None):
    if pattern is None:
        raise ToolError("grep requires 'pattern'")
    if not isinstance(opts, dict):
        opts = {}
    case_sensitive = bool(opts.get("case_sensitive", True))
    try:
        max_results = int(opts.get("max_results", 50))
    except (TypeError, ValueError):
        max_results = 50
    max_results = max(1, min(200, max_results))
    if mode not in ("literal", "regex"):
        raise ToolError("mode must be 'literal' or 'regex', got " + repr(mode))
    flags = 0 if case_sensitive else re.IGNORECASE
    try:
        rx = re.compile(pattern if mode == "regex" else re.escape(pattern), flags)
    except re.error as exc:
        raise ToolError("invalid regular expression: " + str(exc))

    hits = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for name in sorted(filenames):
            fp = Path(dirpath) / name
            try:
                text = fp.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            for i, line in enumerate(text.splitlines(), 1):
                if rx.search(line):
                    rel = fp.relative_to(root).as_posix()
                    hits.append("%s:%d: %s" % (rel, i, line.strip()))
                    if len(hits) >= max_results:
                        return "\n".join(hits) + "\n(%d results, limit reached)" % len(hits)
    return "\n".join(hits) if hits else "(no matches)"


def run_tests(root: Path, python_exe):
    try:
        proc = subprocess.run(
            [python_exe, "-m", "pytest", "-q", "--no-header", "-p", "no:cacheprovider"],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=PYTEST_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        raise ToolError("pytest timed out after %d seconds" % PYTEST_TIMEOUT)
    out = (proc.stdout or "") + (proc.stderr or "")
    return out.strip()[-4000:] or "(pytest produced no output)"


def dispatch(name, args, root: Path, python_exe):
    """Execute a validated tool call and return its string result."""
    if name == "list_dir":
        return list_dir(root, **args)
    if name == "read_file":
        return read_file(root, **args)
    if name == "write_file":
        return write_file(root, **args)
    if name == "grep":
        return grep(root, **args)
    if name == "run_tests":
        return run_tests(root, python_exe)
    raise ToolError("unknown tool: " + str(name))
