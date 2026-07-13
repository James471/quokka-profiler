from pathlib import Path
import subprocess
import sys
from typing import Dict, List, Optional, Tuple

from .utils import pick


# Mirrors the presets in scripts/bash/quokka.
# The third element is the GPU backend string, or None for cpu-only builds.
# For gpu presets the backend is resolved at build time from config.GPU_BACKEND.
PRESETS: Dict[str, Tuple[int, str, Optional[str]]] = {
    "1d":           (1, "Release", None),
    "2d":           (2, "Release", None),
    "3d":           (3, "Release", None),
    "1d-debug":     (1, "Debug",   None),
    "2d-debug":     (2, "Debug",   None),
    "3d-debug":     (3, "Debug",   None),
    "1d-gpu":       (1, "Release", "GPU"),
    "2d-gpu":       (2, "Release", "GPU"),
    "3d-gpu":       (3, "Release", "GPU"),
    "1d-gpu-debug": (1, "Debug",   "GPU"),
    "2d-gpu-debug": (2, "Debug",   "GPU"),
    "3d-gpu-debug": (3, "Debug",   "GPU"),
}


def pick_worktree(base_repo: Path) -> Path:
    """
    Discover all git worktrees reachable from base_repo and let the user pick
    one.  Returns the chosen worktree path (to use as QUOKKA_ROOT).
    """
    result = subprocess.run(
        ["git", "worktree", "list"],
        cwd=base_repo, capture_output=True, text=True,
    )
    if result.returncode != 0:
        sys.exit(f"git worktree list failed in {base_repo}:\n{result.stderr}")

    worktrees: List[Tuple[Path, str]] = []  # (path, label)
    for line in result.stdout.splitlines():
        parts = line.split()
        if not parts:
            continue
        wt_path = Path(parts[0])
        branch = parts[2] if len(parts) >= 3 else parts[1]
        worktrees.append((wt_path, f"{wt_path.name}  {branch}"))

    if not worktrees:
        sys.exit(f"No git worktrees found for {base_repo}")

    labels = [label for _, label in worktrees]
    chosen = pick("Select Quokka worktree (QUOKKA_ROOT):", labels)
    return worktrees[labels.index(chosen)][0]


def pick_preset() -> str:
    return pick("Select build preset:", list(PRESETS.keys()))


def pick_problem(problems_dir: Path) -> str:
    problems = sorted(p.name for p in problems_dir.iterdir() if p.is_dir() and not p.is_symlink())
    return pick("Select a problem:", problems)


def find_input_files(problem: str, inputs_dirs: List[Path]) -> List[Path]:
    """
    Return candidate .toml files from all inputs_dirs whose name starts with
    the same first 5 characters as the problem name (case-insensitive).
    """
    all_tomls = sorted(
        f for d in inputs_dirs if d.is_dir() for f in d.glob("*.toml")
    )
    prefix = problem[:5].lower()
    return [f for f in all_tomls if f.name.lower().startswith(prefix)]

def ask_common_params() -> Tuple[int, Optional[int]]:
    """Ask num_runs and max_timesteps; return both."""
    while True:
        raw = input("\nNumber of benchmark runs per variant [default 3]: ").strip()
        if raw == "":
            num_runs = 3
            break
        if raw.isdigit() and int(raw) >= 1:
            num_runs = int(raw)
            break
        print("  Please enter a positive integer.")

    max_timesteps: Optional[int] = None
    while True:
        raw = input("Max timesteps per run [leave blank to run to tend]: ").strip()
        if raw == "":
            break
        if raw.isdigit() and int(raw) >= 1:
            max_timesteps = int(raw)
            break
        print("  Please enter a positive integer or leave blank.")

    return num_runs, max_timesteps


def pick_input(problem: str, input_dirs: List[Path]) -> Path:
    input_paths = find_input_files(problem, input_dirs)
    if not input_paths:
        dirs = ", ".join(str(d) for d in input_dirs)
        sys.exit(f"No matching .toml files found in: {dirs}")

    def input_source(p: Path) -> str:
        return next((d.parent.name for d in input_dirs if p.parent == d), p.parent.name)
    labels = [f"{p.name}  [{input_source(p)}]" for p in input_paths]
    choice = pick("Select input file:", labels)
    return input_paths[labels.index(choice)]