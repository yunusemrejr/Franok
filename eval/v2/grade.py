#!/usr/bin/env python3
"""Deterministic grader and diagnostic analyzer for Franok V2 evaluation predictions."""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

TOOL_CLASSES = ("compute", "chart", "design", "convert", "timer")
ALL_TOOL_LABELS = (*TOOL_CLASSES, "none")

SAFE_PY_MODULES = frozenset(
    {
        "math",
        "collections",
        "itertools",
        "functools",
        "re",
        "string",
        "bisect",
        "heapq",
        "fractions",
        "decimal",
        "statistics",
    }
)
DISALLOWED_PY_CALLS = frozenset({"__import__", "eval", "exec", "compile", "open", "breakpoint"})
DISALLOWED_PY_ATTR_CALLS = frozenset({"__import__", "eval", "exec", "open", "breakpoint"})

TR_DIACRITICS_RE = re.compile(r"[çğışöüÇĞİŞÖÜ]")
CODE_FENCE_RE = re.compile(r"```[^\n]*\n.*?```", re.DOTALL)
WORD_RE = re.compile(r"[\w']+", re.UNICODE)
ALPHA_WORD_RE = re.compile(r"[A-Za-zçğışöüÇĞİŞÖÜİı']+")

TR_STOPWORDS = frozenset(
    {
        "ve", "bir", "bu", "için", "ile", "olan", "olarak", "daha", "çok", "ama",
        "fakat", "ancak", "veya", "gibi", "kadar", "değil", "var", "yok", "ben",
        "sen", "biz", "siz", "onlar", "evet", "hayır", "nasıl", "neden", "nedir",
        "çünkü", "şekilde", "olur", "eder", "ise", "her", "tüm", "bunu", "şunu",
        "şimdi", "sonra", "önce", "burada", "orada", "kendi", "diğer", "aynı",
        "büyük", "küçük", "yeni", "eski", "yapmak", "olmak", "göre", "karşı",
    }
)

EN_STOPWORDS = frozenset(
    {
        "the", "and", "is", "are", "was", "were", "have", "has", "had", "that",
        "this", "with", "from", "they", "their", "would", "could", "should",
        "about", "which", "there", "because", "into", "your", "you", "can",
        "will", "not", "for", "but", "what", "when", "where", "how", "why",
        "yes", "no", "also", "then", "than", "when", "only", "very", "just",
        "does", "did", "been", "being", "each", "some", "these", "those",
    }
)


def load_prompts(path: Path) -> dict[str, dict[str, Any]]:
    prompts: dict[str, dict[str, Any]] = {}
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        obj = json.loads(line)
        pid = obj.get("id")
        if not isinstance(pid, str) or not pid:
            raise SystemExit(f"Invalid prompt id on line {lineno} of {path}")
        if pid in prompts:
            raise SystemExit(f"Duplicate prompt id {pid!r} on line {lineno} of {path}")
        prompts[pid] = obj
    return prompts


def load_predictions(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and isinstance(data.get("items"), list):
        meta = data.get("meta") if isinstance(data.get("meta"), dict) else {k: v for k, v in data.items() if k != "items"}
        return meta, data["items"]
    raise SystemExit(f"Predictions file {path} must be a JSON object with an 'items' list")


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [str(v) for v in value]
    return []


def _any_regex(patterns: list[str], text: str) -> str | None:
    for pat in patterns:
        if re.search(pat, text, re.IGNORECASE | re.DOTALL):
            return pat
    return None


def _parse_expected_number(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val) if math.isfinite(val) else None
    if isinstance(val, str):
        s = val.strip().replace("−", "-")
        m = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)\s*/\s*([+-]?\d+(?:\.\d+)?)", s)
        if m:
            den = float(m.group(2))
            return float(m.group(1)) / den if den != 0 else None
        try:
            f = float(s.replace(",", ""))
            return f if math.isfinite(f) else None
        except ValueError:
            return None
    return None


def extract_numbers(text: str, lang: str = "en") -> list[float]:
    """Extract numeric values from reply: fractions, scientific notation, thousands, decimals, percentages."""
    normalized = text.replace("−", "-").replace("–", "-").replace("\u00a0", " ")
    values: list[float] = []

    def add(v: float) -> None:
        if math.isfinite(v):
            values.append(v)

    # 1. Explicit fractions (skip date-like a/b/c).
    for m in re.finditer(r"(?<![/\d])([+-]?\d+(?:\.\d+)?)\s*/\s*([+-]?\d+(?:\.\d+)?)(?![/\d])", normalized):
        num = float(m.group(1))
        den = float(m.group(2))
        if den != 0:
            add(num / den)

    # 2. Power-of-10 scientific notation like 6.02 x 10^23 or 6.02 × 10^-4.
    for m in re.finditer(r"([+-]?\d+(?:[.,]\d+)?)\s*[x×*]\s*10\s*\^\s*\(?([+-]?\d+)\)?", normalized, re.IGNORECASE):
        try:
            mant = float(m.group(1).replace(",", "."))
            exp = int(m.group(2))
            if -300 <= exp <= 300:
                add(mant * (10.0 ** exp))
        except (ValueError, OverflowError):
            pass

    # 3. Standard / scientific / comma-grouped / Turkish-decimal numbers.
    num_re = re.compile(
        r"(?<![\w.])([+-]?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:[.,]\d+)?)(?:[eE][+-]?\d+)?)(%?)"
    )
    for m in num_re.finditer(normalized):
        raw, pct = m.group(1), m.group(2)
        parsed_candidates: list[float] = []

        if "e" in raw.lower():
            try:
                parsed_candidates.append(float(raw.replace(",", ".")))
            except ValueError:
                pass
        elif "," in raw and "." in raw:
            if raw.rfind(".") > raw.rfind(","):
                s = raw.replace(",", "")
            else:
                s = raw.replace(".", "").replace(",", ".")
            try:
                parsed_candidates.append(float(s))
            except ValueError:
                pass
        elif "," in raw:
            parts = raw.lstrip("+-").split(",")
            sign = -1.0 if raw.startswith("-") else 1.0
            if len(parts) > 2 and all(len(p) == 3 for p in parts[1:]):
                parsed_candidates.append(sign * float("".join(parts)))
            elif len(parts) == 2 and len(parts[1]) == 3:
                # Could be thousands (en: 1,000) or decimal (tr: 1,250).
                if lang == "tr":
                    parsed_candidates.append(sign * float(f"{parts[0]}.{parts[1]}"))
                    parsed_candidates.append(sign * float("".join(parts)))
                else:
                    parsed_candidates.append(sign * float("".join(parts)))
                    parsed_candidates.append(sign * float(f"{parts[0]}.{parts[1]}"))
            elif len(parts) == 2:
                parsed_candidates.append(sign * float(f"{parts[0]}.{parts[1]}"))
        elif "." in raw:
            parts = raw.lstrip("+-").split(".")
            sign = -1.0 if raw.startswith("-") else 1.0
            if len(parts) > 2 and all(len(p) == 3 for p in parts[1:]):
                parsed_candidates.append(sign * float("".join(parts)))
            elif len(parts) == 2 and len(parts[1]) == 3 and lang == "tr":
                parsed_candidates.append(sign * float(f"{parts[0]}.{parts[1]}"))
                parsed_candidates.append(sign * float("".join(parts)))
            elif len(parts) == 2:
                parsed_candidates.append(sign * float(f"{parts[0]}.{parts[1]}"))
        else:
            try:
                parsed_candidates.append(float(raw))
            except ValueError:
                pass

        for v in parsed_candidates:
            add(v)
            if pct == "%":
                add(v / 100.0)

    return values


def _extract_py_code(reply: str, fn_name: str | None) -> str | None:
    blocks = re.findall(r"```(?:python|py)\b[^\n]*\n(.*?)```", reply, re.IGNORECASE | re.DOTALL)
    if not blocks:
        blocks = re.findall(r"```[^\n]*\n(.*?)```", reply, re.DOTALL)
    if blocks:
        if fn_name:
            for b in blocks:
                if re.search(rf"\bdef\s+{re.escape(fn_name)}\b", b):
                    return b.strip()
        return blocks[0].strip()

    # Fallback: raw Python function/code without fences.
    start_pat = rf"^[ \t]*(?:async\s+)?def\s+{re.escape(fn_name)}\b" if fn_name else r"^[ \t]*(?:async\s+)?def\s+\w+\s*\("
    m = re.search(start_pat, reply, re.MULTILINE)
    if not m:
        return None

    # Include any contiguous leading imports immediately above def.
    prefix = reply[: m.start()].splitlines()
    imports: list[str] = []
    for line in reversed(prefix):
        s = line.strip()
        if not s:
            if imports:
                imports.append(line)
            continue
        if s.startswith(("import ", "from ")):
            imports.append(line)
        else:
            break
    candidate = "\n".join(reversed(imports) if imports else []) + ("\n" if imports else "") + reply[m.start() :]
    lines = candidate.splitlines()

    # If trailing prose causes a SyntaxError, trim trailing lines until it parses.
    for end in range(len(lines), 0, -1):
        chunk = "\n".join(lines[:end]).strip()
        if not chunk:
            continue
        try:
            ast.parse(chunk)
            return chunk
        except SyntaxError:
            continue
    return candidate.strip()


def _validate_py_ast(tree: ast.AST) -> str | None:
    """Reject disallowed imports and dangerous builtin calls before executing candidate Python."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                if top not in SAFE_PY_MODULES:
                    return f"Disallowed import: {alias.name!r}"
        elif isinstance(node, ast.ImportFrom):
            if node.level != 0 or not node.module:
                return "Disallowed relative import"
            top = node.module.split(".", 1)[0]
            if top not in SAFE_PY_MODULES:
                return f"Disallowed import: {node.module!r}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in DISALLOWED_PY_CALLS:
                return f"Disallowed call: {node.func.id!r}"
            if isinstance(node.func, ast.Attribute):
                if node.func.attr in DISALLOWED_PY_ATTR_CALLS:
                    return f"Disallowed call: {node.func.attr!r}"
                if (
                    node.func.attr == "compile"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id in ("builtins", "__builtins__")
                ):
                    return "Disallowed call: 'compile'"
    return None


def grade_code_py(reply: str, check: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    fn_name = check.get("fn_name") or check.get("function")
    tests_raw = check.get("tests")
    tests = _as_list(tests_raw)
    timeout = float(check.get("timeout", 3.0))

    code = _extract_py_code(reply, fn_name)
    if not code:
        return False, {"error_type": "missing_fn", "message": f"No Python code found (expected {fn_name or 'function'})"}

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, {"error_type": "syntax_error", "message": f"{exc.msg} (line {exc.lineno})"}

    unsafe_reason = _validate_py_ast(tree)
    if unsafe_reason is not None:
        return False, {"error_type": "disallowed_code", "message": unsafe_reason}

    test_src = "\n".join(tests)
    harness = r'''
import builtins, json, resource, socket, sys

verdict_path = sys.argv[1]
sys.argv = ["<eval>"]
_open = builtins.open
_orig_import = builtins.__import__
_allowed_mods = {
    "math", "collections", "itertools", "functools", "re", "string",
    "bisect", "heapq", "fractions", "decimal", "statistics",
}

def _deny(*args, **kwargs):
    raise RuntimeError("network disabled in eval sandbox")

socket.socket = _deny
socket.create_connection = _deny

for _lim, _val in (
    (resource.RLIMIT_CPU, (3, 3)),
    (resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024)),
    (resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024)),
):
    try:
        resource.setrlimit(_lim, _val)
    except Exception:
        pass

def _write_verdict(ok, error_type, message):
    with _open(verdict_path, "w", encoding="utf-8") as fh:
        json.dump({"ok": ok, "error_type": error_type, "message": message}, fh)

def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level != 0 or name.split(".", 1)[0] not in _allowed_mods:
        raise ImportError(f"Disallowed import: {name!r}")
    return _orig_import(name, globals, locals, fromlist, level)

safe_builtins = dict(builtins.__dict__)
for _blocked in ("__import__", "eval", "exec", "compile", "open", "breakpoint", "input"):
    safe_builtins.pop(_blocked, None)
safe_builtins["__import__"] = _safe_import

payload = json.loads(sys.stdin.read())
code = payload["code"]
fn_name = payload["fn_name"]
tests = payload["tests"]
ns = {"__name__": "__eval__", "__builtins__": safe_builtins}

try:
    exec(compile(code, "<reply>", "exec"), ns)
except SyntaxError as e:
    _write_verdict(False, "syntax_error", str(e))
    sys.exit(0)
except SystemExit:
    _write_verdict(False, "runtime_error", "candidate exited early")
    sys.exit(0)
except Exception as e:
    _write_verdict(False, "runtime_error", f"{type(e).__name__}: {e}")
    sys.exit(0)

if fn_name and not callable(ns.get(fn_name)):
    _write_verdict(False, "missing_fn", f"Function {fn_name!r} not defined")
    sys.exit(0)

try:
    exec(compile(tests, "<tests>", "exec"), ns)
except AssertionError as e:
    _write_verdict(False, "assertion_error", str(e) or "Assertion failed")
    sys.exit(0)
except SystemExit:
    _write_verdict(False, "runtime_error", "candidate exited early")
    sys.exit(0)
except Exception as e:
    _write_verdict(False, "runtime_error", f"{type(e).__name__}: {e}")
    sys.exit(0)

_write_verdict(True, None, "ok")
'''

    with tempfile.TemporaryDirectory(prefix="franok_py_") as verdict_dir:
        tmpdir = os.path.join(verdict_dir, "work")
        os.mkdir(tmpdir)
        verdict_path = os.path.join(verdict_dir, "verdict.json")
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": tmpdir,
            "TMPDIR": tmpdir,
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        try:
            proc = subprocess.run(
                [sys.executable or "python3", "-I", "-c", harness, verdict_path],
                input=json.dumps({"code": code, "fn_name": fn_name, "tests": test_src}),
                text=True,
                capture_output=True,
                cwd=tmpdir,
                env=env,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return False, {"error_type": "timeout", "message": f"Timed out after {timeout:.1f}s"}

        if os.path.isfile(verdict_path):
            try:
                res = json.loads(Path(verdict_path).read_text(encoding="utf-8"))
                if isinstance(res, dict) and "ok" in res:
                    return bool(res.get("ok")), {
                        "error_type": res.get("error_type"),
                        "message": res.get("message", ""),
                    }
            except (OSError, json.JSONDecodeError):
                pass

    if proc.returncode == -24:
        return False, {"error_type": "timeout", "message": "CPU time limit exceeded"}
    if proc.returncode == 0:
        return False, {"error_type": "runtime_error", "message": "candidate exited early"}
    err = (proc.stderr or "").strip()[:300]
    return False, {"error_type": "runtime_error", "message": err or f"candidate exited early (exit code {proc.returncode})"}


def _strip_js_exports(code: str) -> str:
    code = re.sub(r"^\s*export\s+default\s+", "", code, flags=re.MULTILINE)
    code = re.sub(r"^\s*export\s+(?=(?:async\s+)?(?:function|const|let|var|class)\b)", "", code, flags=re.MULTILINE)
    return code


def _extract_js_code(reply: str, fn_name: str | None) -> str | None:
    blocks = re.findall(r"```(?:javascript|js|mjs|cjs)\b[^\n]*\n(.*?)```", reply, re.IGNORECASE | re.DOTALL)
    if not blocks:
        blocks = re.findall(r"```[^\n]*\n(.*?)```", reply, re.DOTALL)
    if blocks:
        if fn_name:
            for b in blocks:
                if re.search(rf"\b{re.escape(fn_name)}\b", b):
                    return _strip_js_exports(b.strip())
        return _strip_js_exports(blocks[0].strip())

    # Fallback: raw JS function / arrow function without fences.
    if fn_name:
        pats = [
            rf"^[ \t]*(?:export\s+(?:default\s+)?)?(?:async\s+)?function\s+{re.escape(fn_name)}\b",
            rf"^[ \t]*(?:export\s+)?(?:const|let|var)\s+{re.escape(fn_name)}\s*=",
        ]
    else:
        pats = [
            r"^[ \t]*(?:export\s+(?:default\s+)?)?(?:async\s+)?function\s+\w+\s*\(",
            r"^[ \t]*(?:export\s+)?(?:const|let|var)\s+\w+\s*=\s*(?:async\s*)?(?:\([^)]*\)|\w+)\s*=>",
        ]
    m = None
    for pat in pats:
        m = re.search(pat, reply, re.MULTILINE)
        if m:
            break
    if not m:
        return None

    candidate = _strip_js_exports(reply[m.start() :].strip())
    # If there is trailing prose after the top-level brace block, extract balanced block.
    brace_start = candidate.find("{")
    if brace_start != -1:
        depth = 0
        in_str: str | None = None
        escape = False
        for i in range(brace_start, len(candidate)):
            ch = candidate[i]
            if escape:
                escape = False
                continue
            if in_str:
                if ch == "\\":
                    escape = True
                elif ch == in_str:
                    in_str = None
                continue
            if ch in ("'", '"', "`"):
                in_str = ch
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    if end < len(candidate) and candidate[end] == ";":
                        end += 1
                    return candidate[:end].strip()
    return candidate


def grade_code_js(reply: str, check: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    fn_name = check.get("fn_name") or check.get("function")
    tests = _as_list(check.get("tests"))
    timeout = float(check.get("timeout", 3.0))

    code = _extract_js_code(reply, fn_name)
    if not code:
        return False, {"error_type": "missing_fn", "message": f"No JavaScript code found (expected {fn_name or 'function'})"}

    test_src = "\n".join(tests)
    harness = r'''
const fs = require('node:fs');
const vm = require('node:vm');

const verdictPath = process.argv[1];
const payload = JSON.parse(fs.readFileSync(0, 'utf8'));
const { code, fn_name: fnName, tests, vmTimeoutMs } = payload;

const out = (ok, error_type, message) => {
  fs.writeFileSync(verdictPath, JSON.stringify({ ok, error_type, message }), 'utf8');
  process.exit(0);
};

const safeStr = (v, fallback = '') => {
  if (typeof v === 'string') return v;
  if (typeof v === 'number' || typeof v === 'boolean') return String(v);
  return fallback;
};

const readErrProp = (err, key) => {
  if (!err || (typeof err !== 'object' && typeof err !== 'function')) return undefined;
  try {
    const desc = Object.getOwnPropertyDescriptor(err, key);
    if (desc && 'value' in desc) return desc.value;
    const proto = Object.getPrototypeOf(err);
    if (proto) {
      const pdesc = Object.getOwnPropertyDescriptor(proto, key);
      if (pdesc && 'value' in pdesc) return pdesc.value;
    }
  } catch {
    return undefined;
  }
  return undefined;
};

const vmPrelude = `
(() => {
  const _is = Object.is, _keys = Object.keys, _isArray = Array.isArray, _getOwnPropertyNames = Object.getOwnPropertyNames;
  class AssertionError extends Error {
    constructor(message) {
      super(message || 'Assertion failed');
      this.name = 'AssertionError';
      this.code = 'ERR_ASSERTION';
    }
  }
  function deepEq(a, b, seen) {
    if (_is(a, b)) return true;
    if (typeof a !== 'object' || typeof b !== 'object' || a === null || b === null) return false;
    if (Object.getPrototypeOf(a) !== Object.getPrototypeOf(b)) return false;
    if (a instanceof Date) return _is(a.getTime(), b.getTime());
    if (a instanceof RegExp) return a.source === b.source && a.flags === b.flags;
    seen = seen || new Map();
    if (seen.get(a) === b) return true;
    seen.set(a, b);
    if (_isArray(a)) {
      if (!_isArray(b) || a.length !== b.length) return false;
      for (let i = 0; i < a.length; i++) {
        if (!deepEq(a[i], b[i], seen)) return false;
      }
      return true;
    }
    if (a instanceof Set) {
      if (a.size !== b.size) return false;
      for (const v of a) {
        if (!b.has(v)) return false;
      }
      return true;
    }
    if (a instanceof Map) {
      if (a.size !== b.size) return false;
      for (const [k, v] of a) {
        if (!b.has(k) || !deepEq(v, b.get(k), seen)) return false;
      }
      return true;
    }
    const ka = _keys(a);
    const kb = _keys(b);
    if (ka.length !== kb.length) return false;
    for (let i = 0; i < ka.length; i++) {
      const k = ka[i];
      if (!Object.prototype.hasOwnProperty.call(b, k)) return false;
      if (!deepEq(a[k], b[k], seen)) return false;
    }
    return true;
  }
  function assert(cond, msg) {
    if (!cond) throw new AssertionError(msg || 'Assertion failed');
  }
  assert.ok = assert;
  assert.strictEqual = function(a, b, msg) {
    if (!_is(a, b)) throw new AssertionError(msg || ('Expected ' + String(a) + ' === ' + String(b)));
  };
  assert.notStrictEqual = function(a, b, msg) {
    if (_is(a, b)) throw new AssertionError(msg || ('Expected ' + String(a) + ' !== ' + String(b)));
  };
  assert.equal = function(a, b, msg) {
    if (a != b) throw new AssertionError(msg || ('Expected ' + String(a) + ' == ' + String(b)));
  };
  assert.deepStrictEqual = function(a, b, msg) {
    if (!deepEq(a, b)) throw new AssertionError(msg || 'Deep strict equality failed');
  };
  assert.notDeepStrictEqual = function(a, b, msg) {
    if (deepEq(a, b)) throw new AssertionError(msg || 'Deep strict inequality failed');
  };
  assert.deepEqual = assert.deepStrictEqual;
  assert.throws = function(fn, msg) {
    let threw = false;
    try { fn(); } catch (_) { threw = true; }
    if (!threw) throw new AssertionError(msg || 'Expected function to throw');
  };
  Object.freeze(assert);
  const consoleStub = Object.freeze({
    log() {}, warn() {}, error() {}, info() {}, debug() {}, assert: assert.ok,
  });
  Object.defineProperty(globalThis, 'assert', { value: assert, writable: false, configurable: false });
  Object.defineProperty(globalThis, 'console', { value: consoleStub, writable: false, configurable: false });
})();
`;

let userScript;
try {
  userScript = new vm.Script(code, { filename: 'reply.js' });
} catch (err) {
  out(false, 'syntax_error', safeStr(readErrProp(err, 'message'), 'Syntax error'));
}

const ctx = vm.createContext(Object.create(null), {
  codeGeneration: { strings: false, wasm: false },
});

try {
  vm.runInContext(vmPrelude, ctx, { timeout: 500 });
} catch (err) {
  out(false, 'runtime_error', `Sandbox prelude failed: ${safeStr(readErrProp(err, 'message'), 'Error')}`);
}

let inTests = false;
try {
  userScript.runInContext(ctx, { timeout: vmTimeoutMs });
} catch (err) {
  const errCode = safeStr(readErrProp(err, 'code'));
  const errName = safeStr(readErrProp(err, 'name'), 'Error');
  const errMsg = safeStr(readErrProp(err, 'message'), typeof err === 'string' ? err : 'Runtime error');
  if (errCode === 'ERR_SCRIPT_EXECUTION_TIMEOUT') out(false, 'timeout', errMsg);
  if (errName === 'SyntaxError') out(false, 'syntax_error', errMsg);
  out(false, 'runtime_error', `${errName}: ${errMsg}`);
}

if (fnName) {
  let exists = false;
  if (/^[A-Za-z_$][\w$]*$/.test(fnName)) {
    try {
      exists = vm.runInContext(`typeof ${fnName} === 'function'`, ctx, { timeout: 200 });
    } catch {
      exists = false;
    }
  }
  if (!exists) out(false, 'missing_fn', `Function '${fnName}' not defined`);
}

let testScript;
try {
  testScript = new vm.Script(tests, { filename: 'tests.js' });
} catch (err) {
  out(false, 'runtime_error', `Test syntax error: ${safeStr(readErrProp(err, 'message'), 'Syntax error')}`);
}

try {
  inTests = true;
  testScript.runInContext(ctx, { timeout: vmTimeoutMs });
} catch (err) {
  const errCode = safeStr(readErrProp(err, 'code'));
  const errName = safeStr(readErrProp(err, 'name'), 'Error');
  const errMsg = safeStr(readErrProp(err, 'message'), typeof err === 'string' ? err : 'Assertion failed');
  if (errCode === 'ERR_SCRIPT_EXECUTION_TIMEOUT') out(false, 'timeout', errMsg);
  if (errCode === 'ERR_ASSERTION' || errName === 'AssertionError' || inTests) {
    out(false, 'assertion_error', errMsg || 'Assertion failed');
  }
  out(false, 'runtime_error', `${errName}: ${errMsg}`);
}

out(true, null, 'ok');
'''

    with tempfile.TemporaryDirectory(prefix="franok_js_") as tmpdir:
        verdict_path = os.path.join(tmpdir, "verdict.json")
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": tmpdir,
            "TMPDIR": tmpdir,
        }
        try:
            proc = subprocess.run(
                ["node", "-e", harness, verdict_path],
                input=json.dumps(
                    {
                        "code": code,
                        "fn_name": fn_name,
                        "tests": test_src,
                        "vmTimeoutMs": min(2000, max(500, int((timeout - 0.3) * 1000))),
                    }
                ),
                text=True,
                capture_output=True,
                cwd=tmpdir,
                env=env,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return False, {"error_type": "timeout", "message": f"Timed out after {timeout:.1f}s"}
        except FileNotFoundError:
            return False, {"error_type": "runtime_error", "message": "node executable not found"}

        if os.path.isfile(verdict_path):
            try:
                res = json.loads(Path(verdict_path).read_text(encoding="utf-8"))
                if isinstance(res, dict) and "ok" in res:
                    return bool(res.get("ok")), {
                        "error_type": res.get("error_type"),
                        "message": res.get("message", ""),
                    }
            except (OSError, json.JSONDecodeError):
                pass

    if proc.returncode == 0:
        return False, {"error_type": "runtime_error", "message": "candidate exited early"}
    err = (proc.stderr or "").strip()[:300]
    return False, {"error_type": "runtime_error", "message": err or f"candidate exited early (exit code {proc.returncode})"}


def detect_repetition_loop(reply: str) -> bool:
    text = reply.strip()
    if len(text) < 30:
        return False

    words = [w.lower() for w in WORD_RE.findall(text)]
    if len(words) >= 12:
        n4 = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
        repeated_4 = len(n4) - len(set(n4))
        if repeated_4 >= 4 and (repeated_4 / len(n4)) > 0.35:
            return True
    if len(words) >= 12:
        n3 = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
        repeated_3 = len(n3) - len(set(n3))
        if repeated_3 >= 5 and (repeated_3 / len(n3)) > 0.45:
            return True

    # Detect any 15+ char meaningful substring repeated >= 3 non-overlapping times.
    collapsed = re.sub(r"\s+", " ", text)
    if len(collapsed) >= 45:
        seen_positions: dict[str, list[int]] = {}
        win = 15
        for i in range(len(collapsed) - win + 1):
            sub = collapsed[i : i + win]
            if len(re.findall(r"[\w]", sub, re.UNICODE)) < 8:
                continue
            pos = seen_positions.setdefault(sub, [])
            if not pos or i - pos[-1] >= win:
                pos.append(i)
                if len(pos) >= 3:
                    return True
    return False


def detect_wrong_lang(reply: str, expected_lang: str) -> bool:
    if expected_lang not in ("en", "tr"):
        return False
    prose = CODE_FENCE_RE.sub(" ", reply).strip()
    words = [w.lower() for w in ALPHA_WORD_RE.findall(prose)]
    if len(words) < 4:
        return False

    tr_diacritic_words = sum(1 for w in words if TR_DIACRITICS_RE.search(w))
    tr_stop = sum(1 for w in words if w in TR_STOPWORDS)
    en_stop = sum(1 for w in words if w in EN_STOPWORDS)

    if expected_lang == "tr":
        if tr_diacritic_words == 0 and tr_stop == 0 and en_stop >= 2:
            return True
        if en_stop >= 4 and en_stop >= 3 * (tr_stop + tr_diacritic_words):
            return True
        return False

    # expected_lang == "en"
    if tr_stop >= 2 and en_stop == 0:
        return True
    if tr_diacritic_words >= 2 and tr_stop >= 1 and en_stop <= 1:
        return True
    if (tr_stop + tr_diacritic_words) >= 4 and tr_stop >= 2 * max(en_stop, 1):
        return True
    return False


def _strip_echoed_prompt(reply: str, prompt_text: str) -> str:
    """Remove verbatim numeric expressions/clauses copied from the prompt so echoing never passes a number check."""
    if not prompt_text:
        return reply
    cleaned = reply
    # Collect verbatim substrings from the prompt that contain at least one digit (equations, expressions, clauses).
    chunks: set[str] = set()
    for pat in (
        r"[^\s,;?!.][^,;?!.\n]{3,}?\d[^,;?!.\n]*",  # clause containing a digit
        r"[A-Za-z0-9²³⁴⁵⁶⁷⁸⁹ˣ()\[\]{}′'+\-*/^×÷=.,%$]{4,}",  # math/equation token span
    ):
        for m in re.finditer(pat, prompt_text):
            s = m.group(0).strip(" .?!,;:")
            if len(s) >= 5 and any(ch.isdigit() for ch in s):
                chunks.add(s)
    # Also grab contiguous equation/expression fragments like "5x + 7 = 42" or "(x² - 4)/(x - 2)" or "x = 2"
    for m in re.finditer(r"[\w()²³⁴⁵⁶⁷⁸⁹ˣ′'+*/^×÷.\-]+\s*(?:[=+\-*/×÷<>≤≥]\s*[\w()²³⁴⁵⁶⁷⁸⁹ˣ′'+*/^×÷.\-]+)+", prompt_text):
        s = m.group(0).strip(" .?!,;:")
        if len(s) >= 4 and any(ch.isdigit() for ch in s):
            chunks.add(s)
    for chunk in sorted(chunks, key=len, reverse=True):
        cleaned = re.sub(re.escape(chunk), " ", cleaned, flags=re.IGNORECASE)
    return cleaned


def _concluding_segments(cleaned: str) -> list[str]:
    """Return candidate answer segments ordered from most explicit final answer to last sentence/line."""
    segments: list[str] = []
    # 1. Explicit \boxed{...}
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", cleaned)
    if boxed:
        segments.append(boxed[-1])
    # 2. Explicit final-answer cue phrases (take the last match)
    cue = list(
        re.finditer(
            r"\b(?:final\s+answer|the\s+answer|answer|result|therefore|thus|hence|sonuç|cevap|yanıt)\b\s*(?:is|equals|=|:)?\s*([^\n.!?;]{1,60})",
            cleaned,
            re.IGNORECASE,
        )
    )
    if cue:
        segments.append(cue[-1].group(1))
    # 3. Short replies (<= 14 words): entire cleaned reply is the answer
    if len(cleaned.split()) <= 14:
        segments.append(cleaned)
    else:
        # 4. Longer replies: last non-empty line and last sentence
        lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
        if lines:
            segments.append(lines[-1])
            if len(lines) >= 2 and len(lines[-1].split()) <= 4:
                segments.append(lines[-2])
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned.strip()) if s.strip()]
        if sents:
            segments.append(sents[-1])
    return segments


def grade_item(prompt: dict[str, Any], pred: dict[str, Any], diag: dict[str, bool]) -> dict[str, Any]:
    check = prompt.get("check")
    reply = pred.get("reply") or ""
    lang = prompt.get("lang") or pred.get("lang") or "en"

    if not isinstance(check, dict) or not check.get("type"):
        return {
            "applicable": False,
            "type": None,
            "passed": None,
            "detail": {"reason": "no deterministic check"},
        }

    ctype = str(check["type"]).strip()

    if ctype == "regex_any":
        patterns = _as_list(check.get("patterns"))
        forbid = _as_list(check.get("forbid"))
        bad = _any_regex(forbid, reply)
        if bad is not None:
            return {"applicable": True, "type": ctype, "passed": False, "detail": {"forbidden_match": bad}}
        hit = _any_regex(patterns, reply)
        if hit is not None:
            return {"applicable": True, "type": ctype, "passed": True, "detail": {"matched": hit}}
        return {"applicable": True, "type": ctype, "passed": False, "detail": {"reason": "no pattern matched"}}

    if ctype == "regex_all":
        patterns = _as_list(check.get("patterns"))
        forbid = _as_list(check.get("forbid"))
        bad = _any_regex(forbid, reply)
        if bad is not None:
            return {"applicable": True, "type": ctype, "passed": False, "detail": {"forbidden_match": bad}}
        missing = [p for p in patterns if not re.search(p, reply, re.IGNORECASE | re.DOTALL)]
        if not missing and patterns:
            return {"applicable": True, "type": ctype, "passed": True, "detail": {"matched_count": len(patterns)}}
        return {"applicable": True, "type": ctype, "passed": False, "detail": {"missing": missing}}

    if ctype == "number":
        forbid = _as_list(check.get("forbid"))
        bad = _any_regex(forbid, reply)
        if bad is not None:
            return {"applicable": True, "type": ctype, "passed": False, "detail": {"forbidden_match": bad}}
        expected = _parse_expected_number(check.get("expected"))
        tol = float(check.get("tol", check.get("tolerance", 1e-3)))
        prompt_text = str(prompt.get("prompt") or "")
        cleaned = _strip_echoed_prompt(reply, prompt_text)
        segments = _concluding_segments(cleaned)
        extracted: list[float] = []
        for seg in segments:
            seg_vals = extract_numbers(seg, lang=lang)
            for v in seg_vals:
                if v not in extracted:
                    extracted.append(v)
            if expected is not None:
                for val in seg_vals:
                    if abs(val - expected) <= tol:
                        return {
                            "applicable": True,
                            "type": ctype,
                            "passed": True,
                            "detail": {"matched_value": val, "expected": expected, "tol": tol, "segment": seg[:80]},
                        }
        patterns = _as_list(check.get("patterns"))
        reject_neg = expected is not None and expected >= 0
        for seg in segments:
            hit = None
            for pat in patterns:
                for m in re.finditer(pat, seg, re.IGNORECASE | re.DOTALL):
                    if reject_neg and m.start() > 0 and seg[m.start() - 1] in ("-", "−", "–"):
                        continue
                    hit = pat
                    break
                if hit is not None:
                    break
            if hit is not None:
                return {
                    "applicable": True,
                    "type": ctype,
                    "passed": True,
                    "detail": {"fallback_pattern": hit, "expected": expected, "segment": seg[:80]},
                }
        return {
            "applicable": True,
            "type": ctype,
            "passed": False,
            "detail": {"expected": expected, "tol": tol, "extracted": extracted[:10]},
        }

    if ctype == "code_py":
        ok, detail = grade_code_py(reply, check)
        return {"applicable": True, "type": ctype, "passed": ok, "detail": detail}

    if ctype == "code_js":
        ok, detail = grade_code_js(reply, check)
        return {"applicable": True, "type": ctype, "passed": ok, "detail": detail}

    if ctype == "tool":
        expected_tool = str(check.get("expected_tool") or "none").strip()
        predicted_tool = str(pred.get("held_tool") or "none").strip()
        parse_ok = pred.get("tool_parse_ok")
        if expected_tool == "none":
            passed = predicted_tool == "none"
        else:
            passed = (predicted_tool == expected_tool) and bool(parse_ok)
        return {
            "applicable": True,
            "type": ctype,
            "passed": passed,
            "detail": {
                "expected_tool": expected_tool,
                "predicted_tool": predicted_tool,
                "route_match": predicted_tool == expected_tool,
                "tool_parse_ok": parse_ok,
            },
        }

    if ctype == "creative_basic":
        min_words = int(check.get("min_words", 5))
        max_words = int(check.get("max_words", 250))
        min_lines = int(check.get("min_lines", 1))
        max_lines = check.get("max_lines")
        words = WORD_RE.findall(reply)
        non_empty_lines = [l for l in reply.splitlines() if l.strip()]
        failures: list[str] = []
        if diag["empty"]:
            failures.append("empty")
        if len(words) < min_words:
            failures.append(f"words<{min_words} ({len(words)})")
        if len(words) > max_words:
            failures.append(f"words>{max_words} ({len(words)})")
        if len(non_empty_lines) < min_lines:
            failures.append(f"lines<{min_lines} ({len(non_empty_lines)})")
        if max_lines is not None and len(non_empty_lines) > int(max_lines):
            failures.append(f"lines>{int(max_lines)} ({len(non_empty_lines)})")
        if diag["wrong_lang"]:
            failures.append("wrong_lang")
        if diag["repetition_loop"]:
            failures.append("repetition_loop")
        forbid = _as_list(check.get("forbid"))
        bad = _any_regex(forbid, reply)
        if bad is not None:
            failures.append(f"forbidden:{bad}")
        patterns = _as_list(check.get("patterns"))
        if patterns and _any_regex(patterns, reply) is None:
            failures.append("no_pattern_match")
        return {
            "applicable": True,
            "type": ctype,
            "passed": len(failures) == 0,
            "detail": {
                "word_count": len(words),
                "line_count": len(non_empty_lines),
                "failures": failures,
            },
        }

    return {
        "applicable": False,
        "type": ctype,
        "passed": None,
        "detail": {"reason": f"unsupported check type: {ctype}"},
    }


def _rate(num: int, den: int) -> float | None:
    return round(num / den, 4) if den > 0 else None


def summarize_bucket(rows: list[dict[str, Any]]) -> dict[str, Any]:
    det = [r for r in rows if r["grade"]["applicable"]]
    passed = sum(1 for r in det if r["grade"]["passed"])
    return {
        "total": len(rows),
        "graded": len(det),
        "passed": passed,
        "pass_rate": _rate(passed, len(det)),
        "empty": sum(1 for r in rows if r["diagnostics"]["empty"]),
        "truncated": sum(1 for r in rows if r["diagnostics"]["truncated"]),
        "repetition_loop": sum(1 for r in rows if r["diagnostics"]["repetition_loop"]),
        "wrong_lang": sum(1 for r in rows if r["diagnostics"]["wrong_lang"]),
    }


def compute_tool_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    tool_rows = [r for r in rows if r["grade"]["type"] == "tool"]
    non_tool_rows = [r for r in rows if r["grade"]["type"] != "tool"]

    confusion: dict[str, dict[str, int]] = {
        exp: {pred: 0 for pred in ALL_TOOL_LABELS} for exp in ALL_TOOL_LABELS
    }
    pos_total = 0
    pos_route_ok = 0
    pos_parse_ok = 0
    neg_total = 0
    neg_false_triggers = 0
    neg_false_by_tool: Counter[str] = Counter()

    for r in tool_rows:
        d = r["grade"]["detail"]
        exp = d["expected_tool"]
        pred = d["predicted_tool"]
        confusion.setdefault(exp, {p: 0 for p in ALL_TOOL_LABELS})
        confusion[exp][pred] = confusion[exp].get(pred, 0) + 1
        if exp == "none":
            neg_total += 1
            if pred != "none":
                neg_false_triggers += 1
                neg_false_by_tool[pred] += 1
        else:
            pos_total += 1
            if pred == exp:
                pos_route_ok += 1
                if d.get("tool_parse_ok"):
                    pos_parse_ok += 1

    per_class: dict[str, dict[str, Any]] = {}
    tp_sum = fp_sum = fn_sum = 0
    f1s: list[float] = []
    for cls in TOOL_CLASSES:
        tp = confusion.get(cls, {}).get(cls, 0)
        fp = sum(confusion.get(e, {}).get(cls, 0) for e in confusion if e != cls)
        fn = sum(confusion.get(cls, {}).get(p, 0) for p in confusion.get(cls, {}) if p != cls)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        support = tp + fn
        per_class[cls] = {
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }
        tp_sum += tp
        fp_sum += fp
        fn_sum += fn
        if support > 0:
            f1s.append(f1)

    micro_p = tp_sum / (tp_sum + fp_sum) if (tp_sum + fp_sum) > 0 else 0.0
    micro_r = tp_sum / (tp_sum + fn_sum) if (tp_sum + fn_sum) > 0 else 0.0
    micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0

    non_tool_triggers = [r for r in non_tool_rows if r.get("held_tool") is not None]
    non_tool_by_tool = Counter(r["held_tool"] for r in non_tool_triggers)
    non_tool_by_cat = Counter(r.get("category") or "unknown" for r in non_tool_triggers)
    all_false_by_tool = non_tool_by_tool + neg_false_by_tool
    sorted_by_tool = dict(sorted(all_false_by_tool.items(), key=lambda kv: (-kv[1], kv[0])))

    return {
        "tool_eval_count": len(tool_rows),
        "positive_count": pos_total,
        "positive_route_correct": pos_route_ok,
        "positive_route_rate": _rate(pos_route_ok, pos_total),
        "positive_parse_ok": pos_parse_ok,
        "positive_parse_given_route_rate": _rate(pos_parse_ok, pos_route_ok),
        "positive_end_to_end_rate": _rate(pos_parse_ok, pos_total),
        "negative_count": neg_total,
        "negative_false_triggers": neg_false_triggers,
        "negative_false_trigger_rate": _rate(neg_false_triggers, neg_total),
        "micro_precision": round(micro_p, 4),
        "micro_recall": round(micro_r, 4),
        "micro_f1": round(micro_f1, 4),
        "macro_f1": round(sum(f1s) / len(f1s), 4) if f1s else None,
        "per_class": per_class,
        "confusion_matrix": confusion,
        "non_tool_items": len(non_tool_rows),
        "non_tool_false_triggers": len(non_tool_triggers),
        "non_tool_false_trigger_rate": _rate(len(non_tool_triggers), len(non_tool_rows)),
        "non_tool_false_triggers_by_tool": dict(non_tool_by_tool),
        "non_tool_false_triggers_by_category": dict(non_tool_by_cat),
        "false_triggers_by_tool": sorted_by_tool,
    }


def build_false_tool_triggers_summary(tm: dict[str, Any]) -> dict[str, Any]:
    non_tool_count = int(tm["non_tool_false_triggers"])
    non_tool_total = int(tm["non_tool_items"])
    neg_count = int(tm["negative_false_triggers"])
    neg_total = int(tm["negative_count"])
    total_false = non_tool_count + neg_count
    total_non_pos = non_tool_total + neg_total
    return {
        "non_tool_count": non_tool_count,
        "non_tool_total": non_tool_total,
        "non_tool_rate": _rate(non_tool_count, non_tool_total),
        "negative_tool_count": neg_count,
        "negative_tool_total": neg_total,
        "negative_tool_rate": _rate(neg_count, neg_total),
        "total_false_triggers": total_false,
        "total_non_positive": total_non_pos,
        "total_rate": _rate(total_false, total_non_pos),
        "by_tool": dict(tm.get("false_triggers_by_tool") or {}),
    }


def _text_style_stats(reply: str) -> dict[str, Any]:
    words = [w.lower() for w in ALPHA_WORD_RE.findall(reply)]
    sentences = [s.strip() for s in re.split(r"[.!?]+", reply) if ALPHA_WORD_RE.search(s)]
    n_words = len(words)
    n_sents = max(1, len(sentences)) if n_words > 0 else 0
    avg_word_len = (sum(len(w) for w in words) / n_words) if n_words else 0.0
    avg_sent_len = (n_words / n_sents) if n_sents else 0.0
    return {
        "word_count": n_words,
        "avg_word_len": round(avg_word_len, 3),
        "avg_sentence_len": round(avg_sent_len, 3),
        "_vocab": set(words),
    }


def compute_style_pairs(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        pid = r.get("pair_id")
        if pid:
            grouped[str(pid)].append(r)

    pairs: list[dict[str, Any]] = []
    jaccards: list[float] = []
    eli5_wlen: list[float] = []
    tech_wlen: list[float] = []
    eli5_slen: list[float] = []
    tech_slen: list[float] = []
    eli5_wc: list[int] = []
    tech_wc: list[int] = []
    tech_longer_words = 0

    for pair_id in sorted(grouped):
        by_style: dict[str, dict[str, Any]] = {}
        vocabs: dict[str, set[str]] = {}
        lang = grouped[pair_id][0].get("lang")
        for r in grouped[pair_id]:
            style = str(r.get("style") or "unknown")
            st = _text_style_stats(r.get("reply") or "")
            vocabs[style] = st.pop("_vocab")
            by_style[style] = {"id": r["id"], **st}

        entry: dict[str, Any] = {"pair_id": pair_id, "lang": lang, "styles": by_style}
        if "eli5" in by_style and "technical" in by_style:
            a, b = vocabs["eli5"], vocabs["technical"]
            union = a | b
            jaccard = (len(a & b) / len(union)) if union else 0.0
            entry["jaccard_eli5_technical"] = round(jaccard, 4)
            entry["delta_avg_word_len"] = round(by_style["technical"]["avg_word_len"] - by_style["eli5"]["avg_word_len"], 3)
            entry["delta_avg_sentence_len"] = round(
                by_style["technical"]["avg_sentence_len"] - by_style["eli5"]["avg_sentence_len"], 3
            )
            entry["delta_word_count"] = by_style["technical"]["word_count"] - by_style["eli5"]["word_count"]
            jaccards.append(jaccard)
            eli5_wlen.append(by_style["eli5"]["avg_word_len"])
            tech_wlen.append(by_style["technical"]["avg_word_len"])
            eli5_slen.append(by_style["eli5"]["avg_sentence_len"])
            tech_slen.append(by_style["technical"]["avg_sentence_len"])
            eli5_wc.append(by_style["eli5"]["word_count"])
            tech_wc.append(by_style["technical"]["word_count"])
            if by_style["technical"]["avg_word_len"] > by_style["eli5"]["avg_word_len"]:
                tech_longer_words += 1
        pairs.append(entry)

    mean = lambda xs: round(sum(xs) / len(xs), 3) if xs else None
    return {
        "pair_count": len(pairs),
        "complete_eli5_technical_pairs": len(jaccards),
        "mean_jaccard": round(sum(jaccards) / len(jaccards), 4) if jaccards else None,
        "eli5_mean_word_count": mean(eli5_wc),
        "technical_mean_word_count": mean(tech_wc),
        "eli5_mean_word_len": mean(eli5_wlen),
        "technical_mean_word_len": mean(tech_wlen),
        "eli5_mean_sentence_len": mean(eli5_slen),
        "technical_mean_sentence_len": mean(tech_slen),
        "technical_longer_word_len_rate": _rate(tech_longer_words, len(jaccards)),
        "pairs": pairs,
    }


def _fmt_pct(v: float | None) -> str:
    return "-" if v is None else f"{v * 100:.1f}%"


def render_summary_md(report: dict[str, Any]) -> str:
    meta = report["meta"]
    ov = report["overall"]
    diag = report["diagnostics"]
    tm = report["tool_metrics"]
    sp = report["style_pairs"]

    ft = ov.get("false_tool_triggers") or build_false_tool_triggers_summary(tm)
    by_tool_str = ", ".join(f"{tool}={cnt}" for tool, cnt in ft["by_tool"].items()) if ft["by_tool"] else "none"

    lines = [
        "# Franok V2 Evaluation Summary",
        "",
        f"- **Model**: `{meta.get('model')}` (version `{meta.get('version')}`, format `{meta.get('format')}`, params `{meta.get('parameters')}`)",
        f"- **Items**: {ov['total']} total, {ov['graded']} deterministically graded | **Pass rate**: {ov['passed']}/{ov['graded']} ({_fmt_pct(ov['pass_rate'])})",
        f"- **Speed**: {meta.get('avg_tok_per_sec')} tok/s | **Temperature**: {meta.get('temperature')} | **Max tokens**: {meta.get('max_tokens')}",
        f"- **Diagnostics**: empty={diag['empty']} ({_fmt_pct(diag['empty_rate'])}), truncated={diag['truncated']} ({_fmt_pct(diag['truncated_rate'])}), repetition_loop={diag['repetition_loop']} ({_fmt_pct(diag['repetition_loop_rate'])}), wrong_lang={diag['wrong_lang']} ({_fmt_pct(diag['wrong_lang_rate'])})",
        f"- **False tool triggers**: {ft['total_false_triggers']}/{ft['total_non_positive']} ({_fmt_pct(ft['total_rate'])}) | non-tool={ft['non_tool_count']}/{ft['non_tool_total']} ({_fmt_pct(ft['non_tool_rate'])}), negative-tool={ft['negative_tool_count']}/{ft['negative_tool_total']} ({_fmt_pct(ft['negative_tool_rate'])})",
        f"  - Breakdown by tool: {by_tool_str}",
        "",
        "## By Category",
        "",
        "| Category | Graded | Passed | Pass Rate | Empty | Trunc | Loop | Wrong Lang |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cat, s in sorted(report["by_category"].items()):
        lines.append(
            f"| {cat} | {s['graded']}/{s['total']} | {s['passed']} | {_fmt_pct(s['pass_rate'])} | {s['empty']} | {s['truncated']} | {s['repetition_loop']} | {s['wrong_lang']} |"
        )

    lines += [
        "",
        "## By Language",
        "",
        "| Lang | Graded | Passed | Pass Rate | Wrong Lang |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for lang, s in sorted(report["by_lang"].items()):
        lines.append(f"| {lang} | {s['graded']}/{s['total']} | {s['passed']} | {_fmt_pct(s['pass_rate'])} | {s['wrong_lang']} |")

    lines += [
        "",
        "## By Variant Focus",
        "",
        "| Variant Focus | Graded | Passed | Pass Rate |",
        "| --- | ---: | ---: | ---: |",
    ]
    for vf, s in sorted(report["by_variant_focus"].items()):
        lines.append(f"| {vf} | {s['graded']}/{s['total']} | {s['passed']} | {_fmt_pct(s['pass_rate'])} |")

    lines += [
        "",
        "## Tool Metrics",
        "",
        f"- Positive route accuracy: {tm['positive_route_correct']}/{tm['positive_count']} ({_fmt_pct(tm['positive_route_rate'])})",
        f"- Positive end-to-end (route + parse): {tm['positive_parse_ok']}/{tm['positive_count']} ({_fmt_pct(tm['positive_end_to_end_rate'])})",
        f"- Negative false-trigger rate: {tm['negative_false_triggers']}/{tm['negative_count']} ({_fmt_pct(tm['negative_false_trigger_rate'])})",
        f"- Non-tool categories false-trigger rate: {tm['non_tool_false_triggers']}/{tm['non_tool_items']} ({_fmt_pct(tm['non_tool_false_trigger_rate'])})",
        f"- Micro P/R/F1: {tm['micro_precision']:.3f} / {tm['micro_recall']:.3f} / {tm['micro_f1']:.3f} | Macro F1: {tm['macro_f1']}",
    ]

    if sp["complete_eli5_technical_pairs"] > 0:
        lines += [
            "",
            "## Style Pairs (ELI5 vs Technical)",
            "",
            f"- Complete pairs: {sp['complete_eli5_technical_pairs']} | Mean Jaccard: {sp['mean_jaccard']}",
            f"- Word count: ELI5={sp['eli5_mean_word_count']} vs Technical={sp['technical_mean_word_count']}",
            f"- Avg word len: ELI5={sp['eli5_mean_word_len']} vs Technical={sp['technical_mean_word_len']} (technical longer: {_fmt_pct(sp['technical_longer_word_len_rate'])})",
            f"- Avg sentence len: ELI5={sp['eli5_mean_sentence_len']} vs Technical={sp['technical_mean_sentence_len']}",
        ]

    failures = [r for r in report["items"] if r["grade"]["applicable"] and not r["grade"]["passed"]]
    if failures:
        lines += ["", "## Sample Failures (up to 20)", ""]
        for r in failures[:20]:
            snippet = re.sub(r"\s+", " ", (r.get("reply") or "").strip())[:140]
            lines.append(
                f"- `{r['id']}` ({r['category']}/{r['lang']}, `{r['grade']['type']}`): detail=`{json.dumps(r['grade']['detail'], ensure_ascii=False)}` | reply: `{snippet}`"
            )

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Grade Franok V2 evaluation predictions.")
    parser.add_argument("--prompts", type=Path, default=Path("eval/v2/prompts.jsonl"))
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary", type=Path, default=None)
    args = parser.parse_args()

    prompts_by_id = load_prompts(args.prompts)
    pred_meta, predictions = load_predictions(args.predictions)

    scored_items: list[dict[str, Any]] = []
    missing_prompts: list[str] = []

    for pred in predictions:
        pid = pred.get("id")
        prompt = prompts_by_id.get(pid)
        if prompt is None:
            missing_prompts.append(str(pid))
            continue

        reply = pred.get("reply") or ""
        lang = prompt.get("lang") or pred.get("lang") or "en"
        diag = {
            "empty": not reply.strip(),
            "truncated": pred.get("stop_reason") == "limit",
            "repetition_loop": detect_repetition_loop(reply),
            "wrong_lang": detect_wrong_lang(reply, lang),
        }
        grade = grade_item(prompt, pred, diag)

        scored_items.append(
            {
                **pred,
                "category": prompt.get("category", pred.get("category")),
                "subcategory": prompt.get("subcategory", pred.get("subcategory")),
                "variant_focus": prompt.get("variant_focus", pred.get("variant_focus")),
                "lang": lang,
                "pair_id": prompt.get("pair_id", pred.get("pair_id")),
                "style": prompt.get("style", pred.get("style")),
                "grading": prompt.get("grading"),
                "diagnostics": diag,
                "grade": grade,
            }
        )

    if missing_prompts:
        raise SystemExit(f"Predictions contain prompt IDs absent from {args.prompts}: {', '.join(missing_prompts[:10])}")

    def group_summary(key: str, default: str = "unknown") -> dict[str, Any]:
        buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in scored_items:
            buckets[str(item.get(key) or default)].append(item)
        return {k: summarize_bucket(v) for k, v in sorted(buckets.items())}

    n = len(scored_items)
    empty_n = sum(1 for r in scored_items if r["diagnostics"]["empty"])
    trunc_n = sum(1 for r in scored_items if r["diagnostics"]["truncated"])
    loop_n = sum(1 for r in scored_items if r["diagnostics"]["repetition_loop"])
    wlang_n = sum(1 for r in scored_items if r["diagnostics"]["wrong_lang"])

    code_errors = Counter(
        r["grade"]["detail"].get("error_type")
        for r in scored_items
        if r["grade"]["type"] in ("code_py", "code_js") and not r["grade"]["passed"]
    )

    tool_metrics = compute_tool_metrics(scored_items)
    overall = summarize_bucket(scored_items)
    overall["false_tool_triggers"] = build_false_tool_triggers_summary(tool_metrics)

    report = {
        "meta": {
            **pred_meta,
            "prompts_file": str(args.prompts),
            "predictions_file": str(args.predictions),
            "prompts_in_suite": len(prompts_by_id),
            "scored_count": n,
        },
        "overall": overall,
        "by_category": group_summary("category"),
        "by_lang": group_summary("lang"),
        "by_variant_focus": group_summary("variant_focus"),
        "tool_metrics": tool_metrics,
        "diagnostics": {
            "count": n,
            "empty": empty_n,
            "empty_rate": _rate(empty_n, n),
            "truncated": trunc_n,
            "truncated_rate": _rate(trunc_n, n),
            "repetition_loop": loop_n,
            "repetition_loop_rate": _rate(loop_n, n),
            "wrong_lang": wlang_n,
            "wrong_lang_rate": _rate(wlang_n, n),
            "code_error_types": dict(code_errors),
        },
        "style_pairs": compute_style_pairs(scored_items),
        "items": scored_items,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(render_summary_md(report), encoding="utf-8")

    ov = report["overall"]
    print(
        f"Graded {ov['graded']}/{ov['total']} items: {ov['passed']}/{ov['graded']} passed ({_fmt_pct(ov['pass_rate'])}) "
        f"| empty={empty_n} trunc={trunc_n} loop={loop_n} wrong_lang={wlang_n}"
    )


if __name__ == "__main__":
    main()
