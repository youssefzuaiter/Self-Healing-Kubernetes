"""AT3-FRZ-1..3 and the SPEC_04 pin: the frozen boundary of Stage 3 (SPEC_04 Sections 0, 2 and 8).

These tests run the frozen and Stage 2 suites in their own processes. ``rl3/mutation_check.py``
leaves this file out of its mutant runs.
"""
from __future__ import annotations

import ast
import hashlib
import subprocess
import sys

from rl3 import settings
from rl3.tests.helpers import ROOT

STAGE1_TAG, STAGE2_TAG = "stage-1b-frozen", "stage-2-frozen"
FROZEN_FILES = (
    "CLAUDE.md", "docs/DECISIONS.md", "docs/SPEC_01_SIMULATOR.md", "docs/SPEC_02_BASELINES.md",
    "sim/__init__.py", "sim/baselines.py", "sim/config.py", "sim/env.py", "sim/runner.py", "sim/shield.py",
    "sim/workloads.py", "tests/test_stage1a_physics.py", "tests/test_stage1b_baselines.py",
    "tools/mutation_check.py",
)
FROZEN_TEST_COUNT = 1070
STAGE2_TEST_COUNT = 110
STAGE2_PATHS = ("rl", "docs/SPEC_03_RL_TRAINING.md", "results/gate2c", ".github/workflows")


def git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, timeout=120)


def tagged_files(tag: str, *paths: str) -> set[str]:
    return set(git("ls-tree", "-r", "--name-only", tag, "--", *paths).stdout.decode().split())


def present_files(*paths: str) -> set[str]:
    found = set()
    for path in paths:
        target = ROOT / path
        candidates = [target] if target.is_file() else target.rglob("*")
        found |= {str(p.relative_to(ROOT)) for p in candidates if p.is_file() and "__pycache__" not in p.parts}
    return found


def test_at3_frz_1_stage1_files_match_the_tag_and_the_frozen_suite_passes_without_torch():
    for path in FROZEN_FILES:
        tagged = git("show", f"{STAGE1_TAG}:{path}")
        assert tagged.returncode == 0, tagged.stderr
        assert (ROOT / path).read_bytes() == tagged.stdout, f"{path} differs from {STAGE1_TAG}"
    assert present_files("sim", "tests") == tagged_files(STAGE1_TAG, "sim", "tests")
    driver = ("import sys, pytest\n"
              "code = pytest.main(['-q', '-p', 'no:cacheprovider'])\n"
              "print('TORCH_IMPORTED=' + str('torch' in sys.modules))\n"
              "sys.exit(int(code))\n")
    result = subprocess.run([sys.executable, "-B", "-c", driver], cwd=ROOT, capture_output=True, text=True,
                            timeout=900)
    assert result.returncode == 0, result.stdout[-2000:]
    assert f"{FROZEN_TEST_COUNT} passed" in result.stdout and "TORCH_IMPORTED=False" in result.stdout
    assert not list((ROOT / "rl3").rglob("test_*.py"))  # bare pytest must never collect Stage 3


def test_at3_frz_2_stage2_files_match_the_tag_and_the_stage2_suite_passes():
    assert git("rev-parse", f"{STAGE2_TAG}^{{commit}}").stdout.decode().strip() == settings.STAGE2_COMMIT
    for path in sorted(tagged_files(STAGE2_TAG, *STAGE2_PATHS)):
        assert (ROOT / path).read_bytes() == git("show", f"{STAGE2_TAG}:{path}").stdout, path
    assert present_files(*STAGE2_PATHS) == tagged_files(STAGE2_TAG, *STAGE2_PATHS)
    result = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider",
                             "-o", "python_files=check_*.py", "rl/tests"], cwd=ROOT, capture_output=True, text=True,
                            timeout=1800)
    assert result.returncode == 0, result.stdout[-2000:]
    assert f"{STAGE2_TEST_COUNT} passed" in result.stdout.splitlines()[-1]


def module_aliases(tree: ast.AST) -> dict[str, str]:
    """Local names bound to anything imported from ``sim`` or ``rl``."""
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in ("sim", "rl"):
                    aliases[alias.asname or alias.name.split(".")[0]] = alias.name
        elif isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] in ("sim", "rl"):
            for alias in node.names:
                aliases[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    return aliases


def test_at3_frz_3_rl3_uses_no_private_name_of_sim_or_rl_and_neither_imports_rl3():
    problems = []
    for path in sorted((ROOT / "rl3").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        aliases = module_aliases(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] in ("sim", "rl"):
                problems += [f"{path.name}: imports {alias.name}" for alias in node.names
                             if alias.name.startswith("_")]
                problems += [f"{path.name}: imports from {node.module}" for _ in [0]
                             if any(part.startswith("_") for part in node.module.split("."))]
            if isinstance(node, ast.Attribute) and node.attr.startswith("_") and not node.attr.startswith("__"):
                if isinstance(node.value, ast.Name) and node.value.id in aliases:
                    problems.append(f"{path.name}: {node.value.id}.{node.attr}")
    assert problems == []
    for folder in ("sim", "rl"):
        for path in (ROOT / folder).rglob("*.py"):
            assert "rl3" not in path.read_text(encoding="utf-8"), path


def test_spec04_is_pinned_at_version_1_0_2():
    text = (ROOT / settings.SPEC_FILE).read_bytes()
    assert hashlib.sha256(text).hexdigest() == settings.SPEC_SHA256
    assert settings.SPEC_VERSION == "1.0.2" and b"Version 1.0.2" in text
