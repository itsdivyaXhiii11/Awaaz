"""Every file in the project must have an owner in .github/CODEOWNERS. Owner: C."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOT_CREATED_YET = {"docs/presentation.pptx"}
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".ruff_cache", ".venv", "pretrained_models"}


def _rules():
    rules = []
    with open(os.path.join(ROOT, ".github", "CODEOWNERS")) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                path, owner = line.split()
                rules.append((path.lstrip("/"), owner))
    return rules


def _owner(rel, rules):
    for pattern, owner in rules:
        if pattern.endswith("/"):
            if rel.startswith(pattern):
                return owner
        elif rel == pattern:
            return owner
    return None


def test_every_file_has_one_owner():
    rules = _rules()
    missing = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for name in filenames:
            rel = os.path.relpath(os.path.join(dirpath, name), ROOT).replace(os.sep, "/")
            if _owner(rel, rules) is None:
                missing.append(rel)
    assert not missing, f"Files without an owner: {missing}"


def test_no_rule_points_to_a_missing_path():
    for pattern, _ in _rules():
        if pattern in NOT_CREATED_YET:
            continue
        assert os.path.exists(os.path.join(ROOT, pattern)), f"CODEOWNERS path not found: {pattern}"
