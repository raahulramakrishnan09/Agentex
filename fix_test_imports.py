"""One-off: make the unit tests ignore your shell/conda environment variables.

Run from the project folder:   python fix_test_imports.py
Then:                          pytest -v
Replaces any old "load_settings" imports in five test files with the pinned-settings import from tests/unit/helpers.py.
"""
from pathlib import Path

H = "from tests.unit.helpers import "
WANTED = {
    "test_agent_graph.py": H + "unit_settings as load_settings",
    "test_performance.py": H + "default_settings, unit_settings as load_settings",
    "test_ollama_client.py": H + "default_settings, unit_settings as load_settings",
    "test_multi_turn.py": H + "unit_settings as _load_settings",
    "test_assistant.py": H + "unit_settings as _load_settings",
}
OLD_PREFIXES = ("from config import load_settings", H + "unit_settings", H + "default_settings")

for name, wanted in WANTED.items():
    path = Path("tests/unit") / name
    if not path.exists():
        print(f"MISSING  {path}")
        continue
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    kept, first = [], None
    for line in lines:
        if line.startswith(OLD_PREFIXES):  # top-level imports only; indented ones inside tests are left alone
            first = len(kept) if first is None else first
        else:
            kept.append(line)
    if first is None:  # no settings import found: insert after the last import in the file header
        header = [i for i, l in enumerate(kept[:25]) if l.startswith(("from ", "import "))]
        first = (header[-1] + 1) if header else 0
    kept.insert(first, wanted + "\n")
    new_text = "".join(kept)
    changed = new_text != "".join(lines)
    path.write_text(new_text, encoding="utf-8")
    print(f"{'FIXED  ' if changed else 'ok     '}  {path}")