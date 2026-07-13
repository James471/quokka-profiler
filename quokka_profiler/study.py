from __future__ import annotations

import itertools
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .run import CmakeEdit, Run, RuntimeParams


@dataclass
class AxisPoint:
    """One point along an axis — carries whatever cmake/runtime changes that value implies."""
    label: str
    cmake_edit: Optional[CmakeEdit] = None
    runtime_params: Optional[RuntimeParams] = None


@dataclass
class Axis:
    """
    A named dimension of variation.  `values` is the raw list the user supplies;
    `make_point` turns each value into an AxisPoint.
    """
    name: str
    values: List[Any]
    make_point: Callable[[Any], AxisPoint]

    @property
    def points(self) -> List[AxisPoint]:
        return [self.make_point(v) for v in self.values]


def _merge_points(points: Tuple[AxisPoint, ...]) -> Tuple[str, List[CmakeEdit], RuntimeParams]:
    """
    Collapse a tuple of AxisPoints (one per axis) into:
      - a combined label
      - a merged list of CmakeEdits
      - a merged RuntimeParams (params dicts unioned; label is the combined label)
    """
    label = "__".join(p.label for p in points)
    cmake_edits = [p.cmake_edit for p in points if p.cmake_edit is not None]
    merged_params: Dict[str, str] = {}
    for p in points:
        if p.runtime_params is not None:
            merged_params.update(p.runtime_params.params)
    runtime_params = RuntimeParams(label=label, params=merged_params)
    return label, cmake_edits, runtime_params


def _cmake_fingerprint(cmake_edits: List[CmakeEdit]) -> str:
    """Stable string key representing a particular set of cmake edits."""
    return "__".join(e.label for e in cmake_edits) or "no_edits"


@dataclass
class Study:
    """
    An n-D parameter sweep over a base Run.

    For each combination produced by the cartesian product of all axes:
      - cmake edits are merged and a dedicated build is produced (one build per
        unique cmake fingerprint, shared across runtime-only variations)
      - runtime params are merged and benchmark() is called on each combination

    Results are collected and written to <session_dir>/study_results.json.
    """
    name: str
    base_run: Run
    axes: List[Axis] = field(default_factory=list)

    def _all_combinations(self) -> List[Tuple[AxisPoint, ...]]:
        if not self.axes:
            return [()]
        return list(itertools.product(*[ax.points for ax in self.axes]))

    def run_all(self, problems_dir: Path,
                num_runs: int = 3,
                max_timesteps: Optional[int] = None,
                jobs: int = 6,
                verbose: int = 0,
                cmake_extra_args: Optional[Dict[str, str]] = None,
                gpu_backend: Optional[str] = None) -> List[Dict]:
        """
        Execute every combination.  Returns a list of result dicts (one per
        combination), and writes the full list to
        <base_run.session_dir>/study_<name>_results.json.
        """
        combinations = self._all_combinations()
        print(f"\n[study] {self.name}  —  {len(combinations)} combination(s) "
              f"across {len(self.axes)} axis/axes")

        # Group by cmake fingerprint so each unique build is compiled once.
        # Ordered dict preserves first-seen order for deterministic output.
        build_groups: dict[str, Run] = {}
        combo_runs: List[Tuple[str, Run, Tuple[AxisPoint, ...], RuntimeParams]] = []

        for combo in combinations:
            combo_label, cmake_edits, runtime_params = _merge_points(combo)

            # Prepend base_run cmake edits and merge its runtime params so that
            # fixed context set on base_run is inherited by every variant.
            cmake_edits = self.base_run.cmake_edits + cmake_edits
            merged_params = {**self.base_run.runtime_params.params, **runtime_params.params}
            runtime_params = RuntimeParams(label=runtime_params.label, params=merged_params)

            fp = _cmake_fingerprint(cmake_edits)

            if fp not in build_groups:
                # Create a Run variant with these cmake edits; runtime params
                # will be overridden at benchmark time.
                variant = Run(
                    problem=self.base_run.problem,
                    input_file=self.base_run.input_file,
                    session_dir=self.base_run.session_dir,
                    preset=self.base_run.preset,
                    cmake_edits=cmake_edits,
                    runtime_params=runtime_params,
                    launcher=self.base_run.launcher,
                )
                build_groups[fp] = variant
            else:
                # Reuse the already-built Run, just update runtime_params.
                variant = build_groups[fp]

            combo_runs.append((combo_label, variant, combo, runtime_params))

        # Guard: two combos that share a cmake build and collapse to the same
        # run-dir label would overwrite each other's logs and result.json. This
        # can't happen for axes that attach a distinguishing runtime label, but
        # a purely-cmake axis with non-unique labels would trip it — fail fast
        # with a clear message rather than silently clobbering results.
        seen_run_dirs: Dict[Path, str] = {}
        for combo_label, variant, _combo, runtime_params in combo_runs:
            variant.runtime_params = runtime_params
            run_dir = variant._run_dir
            if run_dir in seen_run_dirs:
                raise ValueError(
                    f"Study {self.name!r}: combos {seen_run_dirs[run_dir]!r} and "
                    f"{combo_label!r} both map to run dir {run_dir}. Give their "
                    "axis points distinct labels (or distinct runtime params)."
                )
            seen_run_dirs[run_dir] = combo_label

        all_results: List[Dict] = []
        try:
            # Build each unique cmake variant once.
            built: dict[str, bool] = {}
            for fp, variant in build_groups.items():
                if fp not in built:
                    print(f"\n[study/build] cmake variant: {fp}")
                    ok = variant.build(problems_dir=problems_dir, jobs=jobs, verbose=verbose,
                                       cmake_extra_args=cmake_extra_args, gpu_backend=gpu_backend)
                    built[fp] = ok
                    if not ok:
                        print(f"  Build failed for variant {fp} — skipping its combinations.")

            # Benchmark every combination.
            for combo_label, variant, combo, runtime_params in combo_runs:
                fp = _cmake_fingerprint(variant.cmake_edits)
                if not built.get(fp, False):
                    all_results.append({"label": combo_label, "status": "build_failed"})
                    continue

                # Point the variant at the right runtime params for this combo.
                variant.runtime_params = runtime_params
                print(f"\n[study/run] {combo_label}")
                result = variant.benchmark(num_runs=num_runs, max_timesteps=max_timesteps)
                result["combo_label"] = combo_label
                result["axes"] = {ax.name: pt.label for ax, pt in zip(self.axes, combo)}
                all_results.append(result)
        finally:
            # Remove the symlinks installed into the source repo, leaving build
            # dirs and materialised sources intact (does not force a rebuild).
            for variant in build_groups.values():
                variant.uninstall(problems_dir)

        out_path = self.base_run.session_dir / f"study_{self.name}_results.json"
        out_path.write_text(json.dumps(all_results, indent=2))
        print(f"\n[study] Results written to {out_path}")
        return all_results