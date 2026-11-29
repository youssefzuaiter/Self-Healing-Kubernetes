"""AT-FRZ-1..4: the frozen boundary (SPEC_03 Sections 6.1, 6.2 and 6.6)."""
from __future__ import annotations

import ast
import hashlib
import importlib.metadata
import json
import subprocess
import sys

import torch
from packaging.requirements import Requirement

from rl.tests.helpers import ROOT
from sim.baselines import SimHPABaseline, StaticBaseline, TunedReactiveThresholdController
from sim.runner import run_benchmark_suite
from sim.workloads import benchmark_suite

FROZEN_TAG = "stage-1b-frozen"
FROZEN_FILES = (
    "CLAUDE.md", "docs/DECISIONS.md", "docs/SPEC_01_SIMULATOR.md", "docs/SPEC_02_BASELINES.md",
    "sim/__init__.py", "sim/baselines.py", "sim/config.py", "sim/env.py", "sim/runner.py", "sim/shield.py",
    "sim/workloads.py", "tests/test_stage1a_physics.py", "tests/test_stage1b_baselines.py",
    "tools/mutation_check.py",
)
SPEC_03 = "docs/SPEC_03_RL_TRAINING.md"
SPEC_03_SHA256 = "e77ec1e9267e2152b02ea1c1eff2f87b9465c217f74e9ae234f615b4800d15c7"  # Version 1.0.2
FROZEN_TEST_COUNT = 1070
FORBIDDEN_PACKAGES = ("torch_geometric", "torch_scatter", "stable_baselines3", "kubernetes", "prometheus", "locust")

# SHA-256 of each canonical manifest without its "git" field, as json.dumps(sort_keys=True, indent=2).
# Recorded on this machine (Apple M2, macOS 27.2, Python 3.13.0, NumPy 2.5.5, Gymnasium 1.4.0) from
# `python -B -m sim.runner --output-dir ...` at d325f48, before torch was installed.
REFERENCE_MANIFESTS = {
    "sim_hpa__burst_and_drop__7e6bccf591e5.json": "1a78510e5f55a8a56f5bcef3d77db23f3e098cb2a94aa1b5e100efc760a63a6e",
    "sim_hpa__constant__bd99de269fb0.json": "10e5cdd0c85f6f281734143caa1c63e3a2ad4c9211cc100874d464ee6a28730a",
    "sim_hpa__db_bottleneck__e4dcf26b3332.json": "9db39f30ee161d3b8f619a330749d04c82a2a786f31a1e776be91d78a4ff5ca9",
    "sim_hpa__flash_crowd__4ce44f93945d.json": "380ab95c451c4e26e500d5e8292e660c6e255d9114020494a7a42c321306f746",
    "sim_hpa__gradual_ramp__42f63bac25cf.json": "0faa5f3bc9ecd08b32e68708daa7688063d61c098e17e455347ed18a97b40afc",
    "sim_hpa__seeded_bursty_poisson__d67c902505b3.json": "1faa8a9ab2108622328621491752d4ea3506007c18d275d696ffa54f05737444",
    "sim_hpa__step_jump__d758a7bb4269.json": "ba4a1d0173966b2fe8a917e5c5660eb1c66145fd2c55e332886fa7879014a34c",
    "static__burst_and_drop__7e6bccf591e5.json": "fe0a6e5d13ef0c89144efafe9d9aaa952a38ce8ce338a00e49e52e19d730888c",
    "static__constant__bd99de269fb0.json": "aacf5b9feaacc2f08bf23728c5ea354efe240561ac77856cfc85852ce5a46e0d",
    "static__db_bottleneck__e4dcf26b3332.json": "42a914778d276a3106016afb7e699f7012af9fc94c7fe18d5dbe6ec9a86c2054",
    "static__flash_crowd__4ce44f93945d.json": "d5b9df990b008224e2704afd503eda7d522bd32a5e78ca9de4ca382a05b3b787",
    "static__gradual_ramp__42f63bac25cf.json": "275f5b03b5f62add675b9dff6096a6dd0949f75f717221f8d7c2e7085f4bd669",
    "static__seeded_bursty_poisson__d67c902505b3.json": "a8f28336a9b17738d7ac4bc8c7aff509332bc9b572faab48a4769c726f151e45",
    "static__step_jump__d758a7bb4269.json": "826993977663d8ff037da045971757a2a5d697b46388041ed439857d13ded6ea",
    "tuned_reactive_threshold__burst_and_drop__7e6bccf591e5.json": "c44b5cbc9841e62206c6e27225da93adbaa6593a04491b6b7c91f1de958c5a92",
    "tuned_reactive_threshold__constant__bd99de269fb0.json": "5111341eeab02c21e87d39964369712af22307a2822011f36bd1e1fe473635ae",
    "tuned_reactive_threshold__db_bottleneck__e4dcf26b3332.json": "3519a2add268b4bb026faf5b3a14aa304f6d6aec349eeee96a998c9a93afd418",
    "tuned_reactive_threshold__flash_crowd__4ce44f93945d.json": "3755e0877762b7646c43bf3eb01efb2b9566e793a79bf4596ccf5d04fa5fe71d",
    "tuned_reactive_threshold__gradual_ramp__42f63bac25cf.json": "0fda2bad7c36dee88be76c2f32678a38b7508947191ef62d04548271d7f20c4f",
    "tuned_reactive_threshold__seeded_bursty_poisson__d67c902505b3.json": "7c72527cea4817e3ad37d77203a387aecd4f772e97b21202964af8d3d22e0e6f",
    "tuned_reactive_threshold__step_jump__d758a7bb4269.json": "a897e6a60a917ab77d04bfa04b8c92414d377a5e37027436651cd6e5272b79f2",
}


def git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, timeout=60)


def frozen_pytest(*extra: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", *extra],
                          cwd=ROOT, capture_output=True, text=True, timeout=600)


def test_at_frz_1_frozen_files_match_the_tag_and_the_frozen_suite_passes():
    for path in FROZEN_FILES:
        tagged = git("show", f"{FROZEN_TAG}:{path}")
        assert tagged.returncode == 0, tagged.stderr
        assert (ROOT / path).read_bytes() == tagged.stdout, f"{path} differs from {FROZEN_TAG}"
    # No file was added to or removed from the frozen directories either.
    tagged_tree = set(git("ls-tree", "-r", "--name-only", FROZEN_TAG, "--", "sim", "tests").stdout.decode().split())
    present = {str(p.relative_to(ROOT)) for folder in ("sim", "tests") for p in (ROOT / folder).rglob("*")
               if p.is_file() and "__pycache__" not in p.parts}
    assert present == tagged_tree
    assert hashlib.sha256((ROOT / SPEC_03).read_bytes()).hexdigest() == SPEC_03_SHA256
    assert "Version 1.0.2." in (ROOT / SPEC_03).read_text(encoding="utf-8")
    result = frozen_pytest()
    assert result.returncode == 0, result.stdout[-2000:]
    assert f"{FROZEN_TEST_COUNT} passed" in result.stdout.splitlines()[-1]


def test_at_frz_2_bare_root_pytest_collects_1070_tests_and_never_imports_torch():
    collected = frozen_pytest("--collect-only")
    assert collected.returncode == 0
    assert f"{FROZEN_TEST_COUNT} tests collected" in collected.stdout
    assert "check_" not in collected.stdout and "rl/" not in collected.stdout
    driver = ("import sys, pytest\n"
              "code = pytest.main(['-q', '-p', 'no:cacheprovider'])\n"
              "print('TORCH_IMPORTED=' + str('torch' in sys.modules))\n"
              "sys.exit(int(code))\n")
    result = subprocess.run([sys.executable, "-B", "-c", driver], cwd=ROOT, capture_output=True, text=True,
                            timeout=600)
    assert result.returncode == 0, result.stdout[-2000:]
    assert f"{FROZEN_TEST_COUNT} passed" in result.stdout
    assert "TORCH_IMPORTED=False" in result.stdout


def test_at_frz_3_pinned_environment_reproduces_the_21_canonical_manifests(tmp_path):
    # The pinned environment: every requirement in requirements-rl.txt that applies here is installed exactly.
    applicable = []
    for line in (ROOT / "requirements-rl.txt").read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if line:
            requirement = Requirement(line)
            if requirement.marker is None or requirement.marker.evaluate():
                applicable.append(requirement)
    assert {r.name for r in applicable} == {"numpy", "gymnasium", "pytest", "torch"}
    for requirement in applicable:
        (pin,) = requirement.specifier
        assert pin.operator == "==" and importlib.metadata.version(requirement.name) == pin.version
    assert "torch" in sys.modules and str(torch.__version__).startswith("2.15.0")

    controllers = [StaticBaseline(), SimHPABaseline(), TunedReactiveThresholdController()]
    run_benchmark_suite(controllers, benchmark_suite(42), seed=0, output_dir=tmp_path)
    produced = sorted(path.name for path in tmp_path.iterdir())
    assert produced == sorted(REFERENCE_MANIFESTS)
    for name in produced:
        manifest = json.loads((tmp_path / name).read_text(encoding="utf-8"))
        manifest.pop("git")
        digest = hashlib.sha256(json.dumps(manifest, sort_keys=True, indent=2).encode()).hexdigest()
        assert digest == REFERENCE_MANIFESTS[name], name


def private_frozen_names() -> set[str]:
    names = set()
    for path in (ROOT / "sim").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            candidates = []
            if isinstance(node, ast.Attribute):
                candidates.append(node.attr)
            elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                candidates.append(node.name)
            elif isinstance(node, ast.Name):
                candidates.append(node.id)
            names.update(n for n in candidates if n.startswith("_") and not n.startswith("__"))
    return names


def test_at_frz_4_sim_never_imports_rl_or_torch_and_rl_uses_no_private_frozen_attribute():
    for path in sorted((ROOT / "sim").glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            modules = []
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules = [node.module]
            for module in modules:
                assert module.split(".")[0] not in ("rl", "torch"), f"{path.name} imports {module}"

    private = private_frozen_names()
    assert {"_params", "_window", "_boot_register", "_record_issued_token"} <= private
    rl_files = sorted((ROOT / "rl").rglob("*.py"))
    assert rl_files
    for path in rl_files:
        source = path.read_text(encoding="utf-8")
        for node in ast.walk(ast.parse(source)):
            where = f"{path.relative_to(ROOT)}:{getattr(node, 'lineno', '?')}"
            if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] == "sim":
                assert not any(alias.name.startswith("_") for alias in node.names), where
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                modules = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                assert not any(m.split(".")[0].startswith(FORBIDDEN_PACKAGES) for m in modules), where
            if isinstance(node, ast.Attribute):
                assert node.attr not in private, f"{where} uses private frozen attribute {node.attr}"
                assert not (node.attr == "compile" and isinstance(node.value, ast.Name) and node.value.id == "torch"), where
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in (
                    "getattr", "setattr", "hasattr", "delattr"):
                for argument in node.args[1:2]:
                    if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
                        assert argument.value not in private, where
