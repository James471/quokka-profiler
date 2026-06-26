import os
from pathlib import Path
import subprocess
import re
from typing import List, Tuple

def resolve_path(env_var: str, default: str) -> Path:
	return Path(os.environ.get(env_var, default if os.path.exists(default) else ".")).resolve()

def run(cmd: str, cwd: Path, show: bool = False) -> Tuple[int, str, str]:
    if show:
        print(f"  $ {cmd}")
    r = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True)
    return r.returncode, r.stdout, r.stderr

def pick(prompt: str, options: List[str]) -> str:
    print(f"\n{prompt}")
    for i, opt in enumerate(options, 1):
        print(f"  [{i}] {opt}")
    while True:
        raw = input("  Choice: ").strip()
        if raw.isdigit() and 1 <= int(raw) <= len(options):
            return options[int(raw) - 1]
        print(f"  Please enter a number between 1 and {len(options)}.")

def slug(text: str) -> str:
    """Filesystem-safe slug: lowercase, non-alphanumerics collapsed to underscores."""
    return re.sub(r'[^a-z0-9]+', '_', text.lower()).strip('_')

def write_if_changed(path: Path, content: str) -> None:
    """
    Write content to path only if it differs from what's already there. Leaving
    unchanged files untouched preserves their mtime.
    """
    if path.exists() and path.read_text() == content:
        return
    path.write_text(content)