"""
utils/code_executor.py — Safe code execution sandbox for agent code-execution loops.

Google's Data Science Agent pattern:
  LLM writes Python → execute it on real data → capture output → feed back to LLM → repeat

This module provides the execution layer. Agents call run_code() in a loop:
  1. LLM writes analysis code as a string
  2. run_code() executes it in an isolated namespace with the real DataFrame
  3. stdout, result dict, and any error are returned
  4. If error → feed traceback back to LLM to fix → retry
  5. On success → feed captured output to LLM for reasoning/decisions

Safety:
  - Runs in a fresh namespace each call (no state leakage between rounds)
  - Blocks dangerous builtins: __import__ with network/os modules, exec inside exec
  - Hard timeout via threading (default 60s)
  - Output is capped at MAX_OUTPUT_CHARS to avoid token explosion
"""
from __future__ import annotations

import io
import builtins
import sys
import textwrap
import threading
import traceback
from typing import Any

import pandas as pd
import numpy as np

MAX_OUTPUT_CHARS = 8_000   # cap stdout captured per execution
MAX_RESULT_REPR  = 4_000   # cap repr() of result dict values
EXEC_TIMEOUT_SEC = 60      # hard kill timeout

# Modules the sandbox always provides — agents don't need to import these
_SANDBOX_GLOBALS: dict[str, Any] = {
    "pd": pd,
    "np": np,
    "__builtins__": {
        # allow safe builtins only
        k: __builtins__[k] if isinstance(__builtins__, dict) else getattr(__builtins__, k)
        for k in [
            "abs", "all", "any", "bin", "bool", "bytes", "chr", "dict",
            "dir", "divmod", "enumerate", "filter", "float", "format",
            "frozenset", "getattr", "hasattr", "hash", "hex", "int",
            "isinstance", "issubclass", "iter", "len", "list", "map",
            "max", "min", "next", "object", "oct", "ord", "pow", "print",
            "range", "repr", "reversed", "round", "set", "slice", "sorted",
            "str", "sum", "tuple", "type", "vars", "zip",
            "None", "True", "False", "NotImplemented", "Ellipsis",
            "Exception", "ValueError", "TypeError", "KeyError",
            "IndexError", "AttributeError", "RuntimeError", "StopIteration",
            "ZeroDivisionError", "OverflowError",
        ]
        if (isinstance(__builtins__, dict) and k in __builtins__)
        or (not isinstance(__builtins__, dict) and hasattr(__builtins__, k))
    },
}

# Additional safe imports agents commonly need
_SAFE_IMPORTS = {
    "scipy.stats":           "scipy.stats",
    "sklearn.feature_selection": "sklearn.feature_selection",
    "sklearn.preprocessing":    "sklearn.preprocessing",
    "math":                  "math",
    "statistics":            "statistics",
    "collections":           "collections",
    "itertools":             "itertools",
    "warnings":              "warnings",
}

_SAFE_IMPORT_ROOTS = {
    "collections",
    "itertools",
    "math",
    "numpy",
    "pandas",
    "scipy",
    "sklearn",
    "statistics",
    "warnings",
}

_BLOCKED_IMPORT_ROOTS = {
    "builtins",
    "ctypes",
    "importlib",
    "io",
    "os",
    "pathlib",
    "shutil",
    "socket",
    "subprocess",
    "sys",
}


def _safe_import(name: str, globals=None, locals=None, fromlist=(), level: int = 0):
    """Allow imports only from a small scientific-Python allowlist."""
    if level != 0:
        raise ImportError("Relative imports are not allowed in the sandbox")

    root = name.split(".", 1)[0]
    if root in _BLOCKED_IMPORT_ROOTS or root not in _SAFE_IMPORT_ROOTS:
        raise ImportError(f"Import of '{name}' is not allowed in the sandbox")

    return builtins.__import__(name, globals, locals, fromlist, level)


_SANDBOX_GLOBALS["__builtins__"]["__import__"] = _safe_import


class ExecutionResult:
    """Return value from run_code()."""
    __slots__ = ("stdout", "result", "error", "success")

    def __init__(
        self,
        stdout: str = "",
        result: dict | None = None,
        error: str | None = None,
    ):
        self.stdout  = stdout[:MAX_OUTPUT_CHARS]
        self.result  = result or {}
        self.error   = error
        self.success = error is None

    def to_prompt_str(self) -> str:
        """Format execution output for inclusion in the next LLM prompt."""
        parts = []
        if self.stdout.strip():
            parts.append(f"=== stdout ===\n{self.stdout.strip()}")
        if self.result:
            result_str = _safe_repr(self.result)
            parts.append(f"=== result dict ===\n{result_str}")
        if self.error:
            parts.append(f"=== ERROR ===\n{self.error}")
        return "\n\n".join(parts) if parts else "(no output)"


def _safe_repr(obj: Any, depth: int = 0) -> str:
    """repr() with hard length cap and depth limit."""
    if depth > 3:
        return "..."
    try:
        s = repr(obj)
        return s[:MAX_RESULT_REPR] + ("…" if len(s) > MAX_RESULT_REPR else "")
    except Exception:
        return "<unrepresentable>"


def _build_namespace(df: pd.DataFrame, extra: dict | None = None) -> dict:
    """Fresh execution namespace for each run_code() call."""
    ns: dict[str, Any] = dict(_SANDBOX_GLOBALS)
    ns["df"] = df.copy()    # agent always gets a copy — cannot mutate original
    ns["result"] = {}       # agent writes findings here: result["key"] = value

    # NumPy backwards-compat shims — np.object/np.bool/np.int/np.float were
    # removed in NumPy 1.24. LLMs still generate these; patch them in so the
    # code runs without errors.
    import numpy as _np
    _np_compat = {
        "object":    object,
        "bool":      bool,
        "int":       int,
        "float":     float,
        "complex":   complex,
        "str":       str,
        "long":      int,
        "unicode":   str,
    }
    class _NpCompat:
        """Thin wrapper around numpy that intercepts removed attribute names."""
        def __getattr__(self, name):
            if name in _np_compat:
                return _np_compat[name]
            return getattr(_np, name)
    ns["np"] = _NpCompat()

    # Inject safe imports
    for alias, mod_path in _SAFE_IMPORTS.items():
        try:
            parts = mod_path.split(".")
            top_mod = __import__(parts[0])
            mod = top_mod
            for part in parts[1:]:
                mod = getattr(mod, part)
            ns[alias.split(".")[-1]] = mod
            # Also inject full path alias (e.g. scipy_stats)
            ns[alias.replace(".", "_")] = mod
            # Inject the top-level module too (e.g. scipy) so agent code can
            # reference scipy.stats.xxx without an explicit import statement.
            ns[parts[0]] = top_mod
        except ImportError:
            pass

    # Inject commonly-used sklearn callables as bare names so LLM-generated
    # code can call them without an explicit import (the prompt advertises them
    # as directly available and LLMs skip the import statement).
    try:
        from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
        from sklearn.preprocessing import LabelEncoder, StandardScaler, RobustScaler
        ns["mutual_info_classif"]   = mutual_info_classif
        ns["mutual_info_regression"] = mutual_info_regression
        ns["LabelEncoder"]   = LabelEncoder
        ns["StandardScaler"] = StandardScaler
        ns["RobustScaler"]   = RobustScaler
    except ImportError:
        pass

    if extra:
        ns.update(extra)
    return ns


def _patch_numeric_iter(code: str) -> str:
    """
    Rewrite list comprehensions that iterate over df.columns and apply numeric
    aggregates (.std, .mean, .var, .skew, .kurtosis) — these crash on object/string
    columns.  Replace df.columns with df.select_dtypes(include='number').columns
    when the comprehension body calls a numeric-only stat on each column.

    Handles both inline comprehension form and for-loop form.
    """
    import re
    _NUMERIC_AGG = r"\.(?:std|mean|var|skew|kurtosis|sum|min|max|quantile)\s*\("

    def _replace_columns(m: re.Match) -> str:
        # Only replace if the right-hand side (the body) contains a numeric agg call
        body = m.group(0)
        if re.search(_NUMERIC_AGG, body):
            return body.replace("df.columns", 'df.select_dtypes(include="number").columns', 1)
        return body

    # Match list-comp / generator patterns: [... for VAR in df.columns ...]
    code = re.sub(
        r'\[.+?for\s+\w+\s+in\s+df\.columns.+?\]',
        _replace_columns,
        code,
        flags=re.DOTALL,
    )
    # Match standalone for-loops: for VAR in df.columns:
    # followed within a few lines by a numeric agg — conservative: only rewrite
    # when the loop condition (same line as for) contains a numeric agg.
    code = re.sub(
        r'(for\s+\w+\s+in\s+df\.columns\b.*?' + _NUMERIC_AGG + r')',
        lambda m: m.group(0).replace("df.columns", 'df.select_dtypes(include="number").columns', 1),
        code,
        flags=re.DOTALL,
    )
    return code


def _patch_list_remove(code: str) -> str:
    """
    Replace bare `<var>.remove(<item>)` calls with a safe guard so LLM-generated
    code never crashes with 'list.remove(x): x not in list'.
    Only rewrites standalone statement lines, not inline expressions.
    """
    import re
    patched = re.sub(
        r'^(\s*)(\w+)\.remove\((.+?)\)\s*$',
        r'\1if \3 in \2: \2.remove(\3)',
        code,
        flags=re.MULTILINE,
    )
    return patched


def _fix_bracket_mismatches(code: str) -> str:
    """Fix closing bracket mismatches in LLM-generated code (e.g. '}' closing a '(').

    Uses tokenize so string/comment content is never touched.
    Returns the original code unchanged if tokenizing fails.
    """
    import tokenize as _tok
    import io as _io
    import token as _tkn

    _MATCH   = {'(': ')', '[': ']', '{': '}'}
    _OPENERS = set('([{')
    _CLOSERS = set(')]}')

    try:
        toks = list(_tok.generate_tokens(_io.StringIO(code).readline))
    except _tok.TokenError:
        return code

    stack: list[tuple[int, str]] = []  # (token_idx, expected_closer)
    fixes: dict[int, str] = {}

    for i, t in enumerate(toks):
        if t.type == _tkn.OP:
            if t.string in _OPENERS:
                stack.append((i, _MATCH[t.string]))
            elif t.string in _CLOSERS:
                if stack:
                    _, expected = stack[-1]
                    if t.string == expected:
                        stack.pop()
                    else:
                        # mismatch — replace with what the opener demands
                        stack.pop()
                        fixes[i] = expected

    if not fixes:
        return code

    lines = code.splitlines(keepends=True)
    for i in sorted(fixes.keys(), reverse=True):
        t = toks[i]
        row, col = t.start  # row is 1-based, col is 0-based
        line = lines[row - 1]
        lines[row - 1] = line[:col] + fixes[i] + line[col + 1:]
    return "".join(lines)


def run_code(
    code: str,
    df: pd.DataFrame,
    extra_vars: dict | None = None,
    timeout: float = EXEC_TIMEOUT_SEC,
) -> ExecutionResult:
    """
    Execute agent-generated Python code against a DataFrame.

    Args:
        code:       Python source string from LLM.
        df:         The real DataFrame — a copy is passed to the sandbox.
        extra_vars: Additional variables to inject (e.g. target column name).
        timeout:    Hard execution timeout in seconds.

    Returns:
        ExecutionResult with stdout, result dict, and any error traceback.
    """
    code = textwrap.dedent(code).strip()
    code = _patch_list_remove(code)
    code = _patch_numeric_iter(code)
    code = _fix_bracket_mismatches(code)
    ns   = _build_namespace(df, extra_vars)

    stdout_buf = io.StringIO()
    exec_error: list[str] = []
    exec_done  = threading.Event()

    def _run():
        old_stdout = sys.stdout
        sys.stdout = stdout_buf
        try:
            exec(compile(code, "<agent_code>", "exec"), ns)  # noqa: S102
        except Exception:
            exec_error.append(traceback.format_exc())
        finally:
            sys.stdout = old_stdout
            exec_done.set()

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    finished = exec_done.wait(timeout=timeout)

    if not finished:
        return ExecutionResult(
            stdout=stdout_buf.getvalue(),
            error=f"Execution timed out after {timeout}s",
        )

    stdout_out = stdout_buf.getvalue()

    if exec_error:
        return ExecutionResult(
            stdout=stdout_out,
            error=exec_error[0][:3000],
        )

    # Collect whatever the agent wrote into result{}
    agent_result = ns.get("result", {})
    if not isinstance(agent_result, dict):
        agent_result = {"value": agent_result}

    return ExecutionResult(
        stdout=stdout_out,
        result=agent_result,
    )


def code_execution_loop(
    df: pd.DataFrame,
    task_description: str,
    code_prompt_fn,          # callable(task, prior_outputs) -> str  (LLM code writer)
    max_rounds: int = 3,
    extra_vars: dict | None = None,
    timeout: float = EXEC_TIMEOUT_SEC,
) -> tuple[list[ExecutionResult], list[str]]:
    """
    Run the full generate → execute → observe → fix loop.

    Args:
        df:               Real DataFrame.
        task_description: What the code should compute (injected into each prompt).
        code_prompt_fn:   Callable that takes (task_description, prior_context_str)
                          and returns a Python code string from the LLM.
        max_rounds:       Maximum fix attempts (default 3).
        extra_vars:       Extra variables for sandbox namespace.
        timeout:          Per-execution timeout.

    Returns:
        (results, code_history) — list of ExecutionResult per round, list of code strings.
    """
    results: list[ExecutionResult] = []
    code_history: list[str] = []
    prior_context = ""

    for round_num in range(max_rounds):
        # LLM writes (or fixes) the code
        code = code_prompt_fn(task_description, prior_context)
        code_history.append(code)

        # Execute it
        exec_result = run_code(code, df, extra_vars=extra_vars, timeout=timeout)
        results.append(exec_result)

        if exec_result.success:
            break  # done — pass output to reasoning LLM

        # Build context for next fix attempt
        prior_context = (
            f"Round {round_num + 1} failed.\n"
            f"Code attempted:\n```python\n{code}\n```\n\n"
            f"Error:\n{exec_result.error}\n"
            f"Stdout before error:\n{exec_result.stdout}\n"
            f"Fix the error and try again."
        )

    return results, code_history
