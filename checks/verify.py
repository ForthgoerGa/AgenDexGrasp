#!/usr/bin/env python3
"""Open-source repository verification suite for AgenDexGrasp.

Validates:
1. Module privilege DAG and static import boundaries (`governance/boundaries.toml`).
2. Public `.pyi` stub and `__all__` parity across all 13 core packages.
3. Hygiene checks (no symlinks, no leaked local user paths, private IPs, or secret tokens).
4. Isolated unit tests (`tests/units/*`), sandbox/exposure tests (`tests/exposure`),
   replay & integration tests (`tests/replay`), and cross-embodiment tests (`experiments/cross_embodiment/tests`).
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import io
import json
import os
import re
import subprocess
import sys
import tokenize
import tomllib
from collections.abc import Iterator
from graphlib import TopologicalSorter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RULES_PATH = REPO_ROOT / "governance" / "boundaries.toml"
AREAS = {"library", "packages", "trusted"}
TEST_ROOT = Path("tests/units")
EXTRA_TEST_ROOTS = (Path("tests/exposure"), Path("tests/replay"))
PYTHON_SUFFIXES = {".py", ".pyi"}
TEXT_SUFFIXES = PYTHON_SUFFIXES | {".sh", ".toml", ".yml", ".yaml", ".md", ".json", ".cff", ".urdf", ".txt", ".csv"}
CHECKED_ROOTS = (
    *map(Path, sorted(AREAS)),
    TEST_ROOT,
    *EXTRA_TEST_ROOTS,
    Path("checks"),
    Path("experiments"),
    Path("real_world"),
)
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
OCTET = r"(?:25[0-5]|2[0-4]\d|1?\d?\d)"
HYGIENE_PATTERNS = {
    "personal home path": re.compile(r"/(?:home|Users)/[\w.-]+/"),
    "private IPv4": re.compile(
        rf"(?<![\d.])(?:10\.{OCTET}|172\.(?:1[6-9]|2\d|3[01])|192\.168|"
        rf"100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7]))(?:\.{OCTET}){{2}}(?!\d)"
    ),
    "private IPv6": re.compile(r"\b(?:f[cd][\da-f]{2}|fe[89ab][\da-f]):[\da-f:]*:", re.I),
    "private key": re.compile(r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----"),
    "credential token": re.compile(r"\b(?:ghp_|gho_|sk-)[a-zA-Z0-9_-]+"),
}


def validate_dag(config: dict) -> dict[str, set[str]]:
    modules = config["modules"]
    graph = {k: set(v["imports"]) for k, v in modules.items()}
    order = tuple(TopologicalSorter(graph).static_order())
    if config["version"] != 1 or set(order) != set(modules):
        raise ValueError("invalid boundaries.toml version or cyclic dependency")
    closure: dict[str, set[str]] = {}
    for name in order:
        spec = modules[name]
        root, leaf = spec["path"].split("/")
        if root not in AREAS or leaf != name:
            raise ValueError(f"invalid module path for {name}")
        closure[name] = graph[name].union(*(closure[d] for d in graph[name]))
        for dep in closure[name]:
            if root != "trusted" and modules[dep]["path"].startswith("trusted/"):
                raise ValueError(f"public/library package imports trusted module: {name} -> {dep}")
    return closure


def repository_files() -> set[Path]:
    if (REPO_ROOT / ".git").exists():
        raw = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "ls-files", "--cached", "--others", "--exclude-standard", "-z"]
        )
        return {Path(os.fsdecode(p)) for p in raw.split(b"\0") if p}
    return {
        p.relative_to(REPO_ROOT)
        for p in REPO_ROOT.rglob("*")
        if "__pycache__" not in p.parts and ".git" not in p.parts and not p.name.endswith(".egg-info")
    }


def check_hygiene(rel_file: Path, text: str) -> None:
    if rel_file == Path("tests/replay/test_cap_runtime_incidents.py"):
        addresses = ", ".join(
            f'"{prefix}::{end}"'
            for prefix, end in (("fc00", 1), ("FDFF", 2), ("fe80", 1), ("febf", 2))
        )
        text = text.replace(f"private.extend([{addresses},", "private.extend([", 1)
    for reason, pattern in HYGIENE_PATTERNS.items():
        match = pattern.search(text)
        if match:
            line = text.count("\n", 0, match.start()) + 1
            raise ValueError(f"{rel_file}:{line} forbidden {reason}")


def check_python_comments(rel_file: Path, text: str) -> None:
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        if token.type != tokenize.COMMENT:
            continue
        line, column = token.start
        comment = token.string
        if re.search(r"TODO|FIXME|HACK|XXX", comment, re.IGNORECASE):
            raise ValueError(f"{rel_file}:{line} forbidden comment tag")
        if line == 1 and column == 0 and comment.startswith("#!"):
            continue
        if re.fullmatch(r"# SPDX-License-Identifier: [A-Za-z0-9][A-Za-z0-9.+-]*\s*", comment):
            continue
        if comment.startswith("# INVARIANT: ") and comment.removeprefix("# INVARIANT: ").strip():
            continue
        raise ValueError(f"{rel_file}:{line} invalid Python comment")


def scoped_nodes(tree: ast.Module) -> Iterator[tuple[ast.AST, bool]]:
    pending = [(tree, False)]
    while pending:
        node, lazy = pending.pop()
        yield node, lazy
        inside_fn = lazy or isinstance(node, FUNCTIONS)
        pending.extend((child, inside_fn) for child in ast.iter_child_nodes(node))


def check_python_imports(
    config: dict, rel_file: Path, tree: ast.Module, owner: str | None, source: Path
) -> None:
    modules = config["modules"]
    allowed = {owner, *modules[owner]["imports"]} if owner else set()
    engines = {*config["engine_modules"], config["torch_module"]}
    engine_files = {config["engine_owner_file"], *config["experiment_engine_allowlist"]}
    for node, lazy in scoped_nodes(tree):
        if isinstance(node, ast.Import):
            imports = [(a.name, "") for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                if owner:
                    parts = rel_file.relative_to(source).parts
                    if node.level > len(parts) - (2 if parts[0] == "src" else 0):
                        raise ValueError(f"{rel_file}:{node.lineno} relative import escapes package")
                continue
            imports = [(node.module or "", a.name) for a in node.names]
        else:
            continue
        for module, _symbol in imports:
            if not module:
                continue
            top = module.split(".")[0]
            if top in engines and (not lazy or rel_file.as_posix() not in engine_files):
                raise ValueError(
                    f"{rel_file}:{node.lineno} engine module {module} must be imported lazily in {engine_files}"
                )
            internal = top in modules or top.startswith("dg_")
            if owner and (
                (internal and top not in allowed)
                or top in AREAS | {"checks", "governance", "tests"}
            ):
                raise ValueError(f"{rel_file}:{node.lineno} {owner} cannot import {module}")


def assignment_names(node: ast.stmt) -> set[str]:
    if isinstance(node, ast.Assign):
        return {
            name.id
            for target in node.targets
            for name in ast.walk(target)
            if isinstance(name, ast.Name) and isinstance(name.ctx, ast.Store)
        }
    if isinstance(node, (ast.AnnAssign, ast.AugAssign)) and isinstance(node.target, ast.Name):
        return {node.target.id}
    return set()


def check_exports(package_dir: Path) -> None:
    init = package_dir / "__init__.py"
    stub = package_dir / "public.pyi"
    body = ast.parse(init.read_bytes(), filename=str(init)).body
    defs = [node for node in body if "__all__" in assignment_names(node)]
    if len(defs) != 1 or isinstance(defs[0], ast.AugAssign):
        raise ValueError(f"{init} must define __all__ exactly once")
    exports = ast.literal_eval(defs[0].value)
    names: set[str] = set()
    for node in ast.parse(stub.read_bytes(), filename=str(stub)).body:
        if isinstance(node, (ast.ClassDef, *FUNCTIONS)):
            names.add(node.name)
        elif isinstance(node, getattr(ast, "TypeAlias", ())):
            names.add(node.name.id)
        elif isinstance(node, ast.ImportFrom):
            names.update(a.name for a in node.names if a.asname == a.name)
        else:
            names.update(assignment_names(node))
    missing = set(exports) - names
    extra = {n for n in names - set(exports) if not n.startswith("_")}
    if missing or extra:
        raise ValueError(f"{stub} differs from __all__: missing={sorted(missing)}, extra={sorted(extra)}")


def check_structure(config: dict) -> dict[str, int]:
    validate_dag(config)
    modules = config["modules"]
    roots = {v["path"]: k for k, v in modules.items()}
    binary_roots = tuple(config.get("binary_asset_roots", ()))
    max_source = config["max_source_bytes"]
    max_binary = config.get("max_binary_asset_bytes", 20971520)

    checked_py: set[Path] = set()
    for root in CHECKED_ROOTS:
        abs_root = REPO_ROOT / root
        if not abs_root.exists():
            continue
        if abs_root.is_symlink():
            raise ValueError(f"symlinked directory: {root}")
        for dirpath, dirs, filenames in os.walk(abs_root):
            dirs[:] = [d for d in dirs if d != "__pycache__" and not d.endswith(".egg-info")]
            for name in dirs + filenames:
                p = Path(dirpath) / name
                if p.is_symlink():
                    raise ValueError(f"symlink forbidden: {p.relative_to(REPO_ROOT)}")
                if p.is_file() and p.suffix in PYTHON_SUFFIXES:
                    checked_py.add(p.relative_to(REPO_ROOT))

    file_count = 0
    for rel in sorted(checked_py | repository_files()):
        if any(part.endswith(".egg-info") or part == "__pycache__" for part in rel.parts):
            continue
        abs_p = REPO_ROOT / rel
        if abs_p.is_symlink():
            raise ValueError(f"symlink forbidden: {rel}")
        if not abs_p.is_file():
            continue
        size = abs_p.stat().st_size
        in_binary_root = any(rel.as_posix().startswith(b + "/") for b in binary_roots)
        limit = max_binary if in_binary_root else max_source
        if size > limit:
            raise ValueError(f"{rel}: {size} bytes exceeds limit {limit}")
        if rel.suffix in TEXT_SUFFIXES:
            text = abs_p.read_text(encoding="utf-8")
            check_hygiene(rel, text)
            if rel.suffix in PYTHON_SUFFIXES:
                if rel in checked_py:
                    check_python_comments(rel, text)
                owner = None
                source = Path(rel.parts[0])
                unit_test = TEST_ROOT in rel.parents
                if unit_test or rel.parts[0] in AREAS:
                    source = Path(*rel.parts[: 3 if unit_test else 2])
                    owner = source.name if unit_test else roots.get(source.as_posix())
                    if owner not in modules:
                        raise ValueError(f"unregistered module path: {rel}")
                tree = ast.parse(text, filename=str(rel))
                check_python_imports(config, rel, tree, owner, source)
        file_count += 1

    for name, spec in modules.items():
        check_exports(REPO_ROOT / spec["path"] / "src" / name)
    return {"declared_modules": len(modules), "files_verified": file_count}


def module_roots(config: dict, names: set[str]) -> list[str]:
    roots = []
    for name in sorted(names):
        src_dir = REPO_ROOT / config["modules"][name]["path"] / "src"
        if src_dir.is_dir():
            roots.append(str(src_dir.resolve()))
    return roots


@contextlib.contextmanager
def scoped_sys_env(allowed_roots: list[str] | None, internal_names: set[str], extra_paths: list[str] | None = None):
    saved_path = list(sys.path)
    saved_mods = {}
    for mod_name in list(sys.modules):
        if mod_name.split(".")[0] in internal_names:
            saved_mods[mod_name] = sys.modules.pop(mod_name)
    if allowed_roots is not None:
        cwd_res = Path.cwd().resolve()
        clean_sys = [
            e
            for e in saved_path
            if e not in {"", "."}
            and Path(e).resolve() not in {cwd_res, REPO_ROOT, REPO_ROOT / "checks"}
            and REPO_ROOT not in Path(e).resolve().parents
        ]
        sys.path[:] = [*(extra_paths or []), *allowed_roots, *clean_sys]
    try:
        yield
    finally:
        sys.path[:] = saved_path
        for mod_name in list(sys.modules):
            if mod_name.split(".")[0] in internal_names:
                sys.modules.pop(mod_name, None)
        sys.modules.update(saved_mods)


def run_suite(
    directory: Path,
    allowed_roots: list[str] | None,
    internal_names: set[str],
    *,
    extra_paths: list[str] | None = None,
    top_dir: Path | None = None,
) -> int:
    import unittest

    with scoped_sys_env(allowed_roots, internal_names, extra_paths=extra_paths), contextlib.redirect_stdout(sys.stderr):
        suite = unittest.TestLoader().discover(
            str(directory), pattern="test_*.py", top_level_dir=str(top_dir or directory)
        )
        result = unittest.TextTestRunner(stream=sys.stderr, verbosity=1).run(suite)
    if not result.testsRun or result.skipped or not result.wasSuccessful():
        raise ValueError(f"test suite {directory.relative_to(REPO_ROOT)} had failures or skips")
    return result.testsRun


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--structure-only", action="store_true", help="Run static boundary and hygiene checks only")
    args = parser.parse_args()

    os.chdir(REPO_ROOT)
    config = tomllib.loads(RULES_PATH.read_text(encoding="utf-8"))
    closure = validate_dag(config)
    report: dict[str, object] = dict(check_structure(config))

    if not args.structure_only:
        all_names = set(config["modules"]) | {"cloud_grasp", "real_world"}
        report["check_self_tests"] = run_suite(REPO_ROOT / "checks", None, set())
        unit_counts: dict[str, int] = {}
        for name in sorted(config["modules"]):
            tdir = REPO_ROOT / TEST_ROOT / name
            allowed = {name} | closure[name]
            unit_counts[name] = run_suite(tdir, module_roots(config, allowed), all_names)
        report["unit_tests"] = unit_counts

        all_roots = module_roots(config, set(config["modules"]))
        extra = [
            str((REPO_ROOT / "real_world").parent.resolve()),
            str((REPO_ROOT / "experiments" / "cross_embodiment").resolve()),
        ]
        integration_counts: dict[str, int] = {}
        for sdir in EXTRA_TEST_ROOTS:
            integration_counts[sdir.name] = run_suite(
                REPO_ROOT / sdir, all_roots, all_names, extra_paths=extra
            )
        xemb_tests = REPO_ROOT / "experiments" / "cross_embodiment" / "tests"
        if xemb_tests.is_dir():
            integration_counts["cross_embodiment"] = run_suite(
                xemb_tests,
                all_roots,
                all_names,
                extra_paths=[str((REPO_ROOT / "experiments" / "cross_embodiment").resolve())],
            )
        report["integration_tests"] = integration_counts

    report["status"] = "PASS"
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(json.dumps({"status": "FAIL", "reason": str(exc)}, indent=2))
        raise SystemExit(1)
