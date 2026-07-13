from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from .utils import run, write_if_changed
from .run_utils import PRESETS


@dataclass
class CmakeEdit:
    """A named transformation applied to a problem's CMakeLists.txt at build time."""
    label: str
    fn: Callable[[str], str] = field(repr=False)
    cmake_args: Dict[str, str] = field(default_factory=dict)

    def apply(self, text: str) -> str:
        return self.fn(text)


@dataclass
class RuntimeParams:
    """A named set of key=value pairs appended to the executable command line."""
    label: str
    params: Dict[str, str] = field(default_factory=dict)

    def as_args(self) -> str:
        """Return params formatted as a command-line string."""
        return "".join(f" {k}={v}" for k, v in self.params.items())


@dataclass
class Run:
    """
    One concrete Quokka execution: a problem built from source, run against a
    specific input file, with optional CMakeLists edits applied at build time
    and optional runtime parameters appended to the command line.

    session_dir:      root directory for all outputs from this run.  The layout is:
                        <session_dir>/
                          <problem>[__<cmake_label>]/src/    cmake-edited sources
                          <problem>[__<cmake_label>]/build/  compiled executable
                          runs/<params_label>/               per-run logs

    cmake_edits:      list of CmakeEdit objects applied in order to the
                      problem's CMakeLists.txt before building.

    runtime_params:   RuntimeParams object whose key=value pairs are appended
                      to the executable command line.
    """

    problem: str                                                    # e.g. "RadhydroShock"
    input_file: Path                                                # absolute path to .toml
    session_dir: Path                                               # root for all outputs
    preset: str = "1d"                                              # build preset, e.g. "1d", "3d"
    cmake_edits: List[CmakeEdit] = field(default_factory=list)
    runtime_params: RuntimeParams = field(default_factory=lambda: RuntimeParams(label="default"))
    launcher: Optional[str] = None                                  # e.g. "srun -N 1 -n 1 -c 8 --gres=gpu:1"
    exe: Optional[Path] = field(default=None, init=False, repr=False)

    @property
    def label(self) -> str:
        """Human-readable identifier combining problem, input stem, and params."""
        parts = [self.problem, self.input_file.stem]
        if self.runtime_params.params:
            parts.append(self.runtime_params.label)
        return "__".join(parts)

    @property
    def _problem_dir(self) -> Path:
        """Directory under session_dir dedicated to this problem + cmake variant."""
        name = self.problem
        if self.cmake_edits:
            labels = "_".join(e.label for e in self.cmake_edits)
            name = f"{self.problem}__{labels}"
        return self.session_dir / name

    @property
    def _build_dir(self) -> Path:
        return self._problem_dir / "build"

    @property
    def _src_dir(self) -> Path:
        return self._problem_dir / "src"

    @property
    def _run_dir(self) -> Path:
        """Directory for run logs, named by cmake+runtime labels or input filename."""
        parts = []
        if self.cmake_edits:
            parts.append("_".join(e.label for e in self.cmake_edits))
        if self.runtime_params.params:
            parts.append(self.runtime_params.label)
        run_label = "__".join(parts) if parts else self.input_file.name
        return self.session_dir / "runs" / run_label

    # ------------------------------------------------------------------ #
    # build                                                                #
    # ------------------------------------------------------------------ #

    def materialise(self, problems_dir: Path) -> str:
        """
        Apply cmake_edits to the problem source and write the result into
        _src_dir, renaming the variant's target and source files so it can
        coexist with the original in the same build tree.  Returns the new
        problem name.

        If there are no cmake_edits the original problem name is returned and
        nothing is written — the repo source is used as-is.
        """
        if not self.cmake_edits:
            return self.problem

        labels = "_".join(e.label for e in self.cmake_edits)
        new_name = f"{self.problem}__{labels}"
        src = problems_dir / self.problem
        dst = self._src_dir
        dst.mkdir(parents=True, exist_ok=True)

        # Source files whose names embed the problem name get renamed so the
        # variant can coexist with the original; the same renamed tokens must be
        # rewritten wherever CMakeLists.txt references those files by name.
        renamed_files = {
            f.name: f.name.replace(self.problem, new_name)
            for f in src.iterdir()
            if f.is_file() and f.suffix in (".cpp", ".H") and self.problem in f.name
        }

        desired: Dict[str, str] = {}
        for f in sorted(src.iterdir()):
            if not f.is_file():
                continue
            try:
                text = f.read_text()
            except UnicodeDecodeError:
                continue
            if f.name == "CMakeLists.txt":
                for edit in self.cmake_edits:
                    text = edit.apply(text)
                text = _rename_cmake_target(text, self.problem, new_name, renamed_files)
                desired["CMakeLists.txt"] = text
            elif f.suffix in (".cpp", ".H"):
                desired[renamed_files.get(f.name, f.name)] = text.replace(self.problem, new_name)
            else:
                desired[f.name] = text

        for name, content in desired.items():
            write_if_changed(dst / name, content)

        # Prune files that no longer belong.
        for existing in dst.iterdir():
            if existing.is_file() and existing.name not in desired:
                existing.unlink()

        return new_name

    def _install(self, problems_dir: Path, new_name: str) -> None:
        """
        Symlink problems_dir/<new_name> -> _src_dir so CMake discovers the
        variant as a distinct named target.  An existing correct symlink is
        reused; a stale one is replaced.
        """
        link = problems_dir / new_name
        target = self._src_dir.resolve()
        if link.is_symlink() and link.resolve() == target:
            return
        if link.is_symlink() or link.exists():
            link.unlink() if link.is_symlink() else shutil.rmtree(link)
        link.symlink_to(target)
        print(f"[install] {link} -> {target}")

    def uninstall(self, problems_dir: Path) -> None:
        """
        Remove the symlink installed into problems_dir by _install, leaving the
        materialised src and the build directory intact.  Safe to call when no
        symlink was ever installed (no cmake edits) or it was already removed.

        Removing the symlink does NOT force a rebuild next time: the per-variant
        build directory and source mtimes are preserved, and _install recreates
        an identical symlink before the next build, so Ninja still sees up-to-
        date objects.  It only avoids leaving stale symlinks in the source repo.
        """
        if not self.cmake_edits:
            return
        labels = "_".join(e.label for e in self.cmake_edits)
        link = problems_dir / f"{self.problem}__{labels}"
        if link.is_symlink():
            link.unlink()
            print(f"[uninstall] {link}")

    def build(self, problems_dir: Path, jobs: int = 6, verbose: int = 0,
              cmake_extra_args: Optional[Dict[str, str]] = None,
              gpu_backend: Optional[str] = None) -> bool:
        """
        Build the problem into _build_dir.  For cmake-edited variants, writes
        the renamed sources into _src_dir, installs a symlink into problems_dir,
        and reconfigures CMake so the new target is discovered.  Populates
        self.exe on success.  Returns True on success.

        cmake_extra_args: extra -D flags appended after preset flags (e.g.
            {"HDF5_ROOT": "$PAWSEY_HDF5_HOME"}).  Values are expanded via
            os.path.expandvars before use.
        gpu_backend: AMReX GPU backend string (e.g. "HIP", "CUDA") used when
            the preset requests a GPU build (preset name ends in "-gpu" or
            "-gpu-debug").  Ignored for cpu presets.
        verbose=0: print only errors.
        verbose=1: also print cmake configure and ninja build output.
        """
        def _print_output(stdout: str, stderr: str) -> None:
            if stdout.strip():
                print(stdout.strip())
            if stderr.strip():
                print(stderr.strip())

        problem_name = self.materialise(problems_dir)
        quokka_root = problems_dir.parent.parent
        build_dir = self._build_dir
        build_dir.mkdir(parents=True, exist_ok=True)

        if self.cmake_edits:
            self._install(problems_dir, problem_name)
            cache_file = build_dir / "CMakeCache.txt"
            if cache_file.exists():
                cache_file.unlink()
                print(f"[cmake] Cleared CMakeCache.txt (source was edited)")

        dim, build_type, gpu_sentinel = PRESETS[self.preset]
        cmake_args = (
            f"cmake -B {build_dir} -S {quokka_root} -G Ninja"
            f" -DCMAKE_BUILD_TYPE={build_type}"
            f" -DAMReX_SPACEDIM={dim}"
        )
        if gpu_sentinel is not None:
            if gpu_backend is None:
                raise RuntimeError(
                    f"Preset '{self.preset}' requires a GPU build but no gpu_backend "
                    f"was supplied.  Set MACHINE and GPU_BACKENDS in config.toml, or "
                    f"pass gpu_backend= explicitly."
                )
            cmake_args += f" -DAMReX_GPU_BACKEND={gpu_backend}"
        if cmake_extra_args:
            for key, val in cmake_extra_args.items():
                expanded = os.path.expandvars(val)
                cmake_args += f' -D{key}="{expanded}"'
        for edit in self.cmake_edits:
            for key, val in edit.cmake_args.items():
                cmake_args += f' -D{key}="{val}"'
        print(f"[cmake] Configuring in {build_dir}  (preset={self.preset})")
        ret, out, err = run(cmake_args, cwd=build_dir)
        if verbose >= 1:
            _print_output(out, err)
        if ret != 0:
            if verbose < 1:
                _print_output(out, err)
            print(f"  ERROR: cmake configure failed")
            return False

        print(f"[build] {problem_name}  (-j{jobs})")
        ret, out, err = run(f"ninja -C {build_dir} -j {jobs} {problem_name}", cwd=build_dir)
        if verbose >= 1:
            _print_output(out, err)
        if ret != 0:
            if verbose < 1:
                _print_output(out, err)
            print(f"  ERROR: ninja build failed")
            return False

        exe = build_dir / f"src/problems/{problem_name}/{problem_name}"
        if not exe.exists():
            print(f"  ERROR: executable not found at {exe}")
            return False

        self.exe = exe
        return True

    # ------------------------------------------------------------------ #
    # run                                                                  #
    # ------------------------------------------------------------------ #

    def _cmd(self, runtime_params: Optional[RuntimeParams] = None) -> str:
        """Assemble the shell command for one execution."""
        assert self.exe is not None, "call build() before execute()"
        params = runtime_params if runtime_params is not None else self.runtime_params
        exe_cmd = f"{self.exe} {self.input_file}{params.as_args()}"
        if self.launcher:
            return f"{self.launcher} {exe_cmd}"
        return exe_cmd

    def execute(self, run_path: Path,
                show: bool = False,
                runtime_params: Optional[RuntimeParams] = None) -> Tuple[int, str, str]:
        """
        Run the executable once, streaming output line-by-line to quokka.log
        in run_path.  Returns (returncode, stdout, stderr).
        """
        if run_path.exists():
            shutil.rmtree(run_path)
        run_path.mkdir(parents=True)
        cmd = self._cmd(runtime_params)
        if show:
            print(f"  $ {cmd}")

        log_path = run_path / "quokka.log"
        stdout_lines: List[str] = []
        stderr_lines: List[str] = []

        t0 = time.time()
        with open(log_path, "w") as log:
            proc = subprocess.Popen(
                cmd, shell=True, cwd=run_path,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            # Interleave stdout and stderr into the log as they arrive.
            import selectors
            sel = selectors.DefaultSelector()
            sel.register(proc.stdout, selectors.EVENT_READ, data=("stdout", stdout_lines))
            sel.register(proc.stderr, selectors.EVENT_READ, data=("stderr", stderr_lines))
            open_fds = 2
            while open_fds:
                for key, _ in sel.select():
                    stream_name, buf = key.data
                    line = key.fileobj.readline()
                    if line:
                        buf.append(line)
                        log.write(line)
                        log.flush()
                    else:
                        sel.unregister(key.fileobj)
                        open_fds -= 1
            proc.wait()
        elapsed = time.time() - t0

        stdout = "".join(stdout_lines)
        stderr = "".join(stderr_lines)
        rc = proc.returncode

        # Prepend a one-line summary so the log is self-describing.
        fom = _parse_mupdates(stdout)
        summary = (
            f"exit={rc}  elapsed={elapsed:.3f}s  "
            f"Mupdates/s={fom if fom is not None else 'N/A'}\n\n"
        )
        original = log_path.read_text()
        log_path.write_text(summary + original)

        return rc, stdout, stderr

    def benchmark(self, num_runs: int = 3,
                  max_timesteps: Optional[int] = None) -> Dict:
        """
        Run num_runs times and return a result dict with keys:
          label, status, mupdates, exit_codes, mean, min, max, stdev, params.
        A run counts as usable as long as it emits a Mupdates/s figure; its
        process exit code is recorded in exit_codes (it may be non-zero for
        timestep-capped benchmarks that skip end-of-run verification).
        Logs are written to _run_dir/run_<i>.log.
        """
        result: Dict = {
            "label": self.label,
            "status": "failed",
            "mupdates": [],
            "exit_codes": [],
            "mean": None, "min": None, "max": None, "stdev": None,
            "params": dict(self.runtime_params.params),
        }

        extra = dict(self.runtime_params.params)
        if max_timesteps is not None:
            extra["max_timesteps"] = str(max_timesteps)
        bench_params = RuntimeParams(label=self.runtime_params.label, params=extra)

        runs_dir = self._run_dir
        runs_dir.mkdir(parents=True, exist_ok=True)

        ts_desc = f"max_timesteps={max_timesteps}" if max_timesteps else "run to tend"
        print(f"\n[run] {self.label}  ({num_runs} iterations, {ts_desc})")

        mupdates: List[float] = []
        exit_codes: List[int] = []
        for i in range(1, num_runs + 1):
            run_path = runs_dir / f"run_{i}"
            print(f"  run {i}/{num_runs} ... ", end="", flush=True)
            t0 = time.time()
            rc, stdout, _ = self.execute(run_path=run_path, runtime_params=bench_params)
            elapsed = time.time() - t0
            fom = _parse_mupdates(stdout)

            # A Mupdates/s figure means the run produced a usable benchmark
            # number, so we keep it even when rc != 0: benchmarks are often
            # capped at max_timesteps, so Quokka skips end-of-run verification
            # and exits non-zero despite a valid performance measurement. The
            # exit code is recorded so consumers can audit it.
            if fom is None:
                print(f" ERROR: No Mupdates/s found in output — see {run_path / 'quokka.log'}")
                result["exit_codes"] = exit_codes
                return result
            if rc != 0:
                print(f" (exit {rc}, FOM still recorded) ", end="")

            mupdates.append(fom)
            exit_codes.append(rc)
            print(f"{fom:.4f} Mupdates/s  ({elapsed:.3f}s wall)")

        mean = sum(mupdates) / len(mupdates)
        result.update({
            "status": "success",
            "mupdates": mupdates,
            "exit_codes": exit_codes,
            "mean": mean,
            "min": min(mupdates),
            "max": max(mupdates),
            "stdev": (sum((m - mean) ** 2 for m in mupdates) / len(mupdates)) ** 0.5,
        })
        print(f"  mean={result['mean']:.4f}  min={result['min']:.4f}  "
              f"max={result['max']:.4f}  stdev={result['stdev']:.4f}  Mupdates/s")

        result_path = runs_dir / "result.json"
        result_path.write_text(json.dumps(result, indent=2))
        print(f"  saved → {result_path}")
        return result


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _rename_cmake_target(text: str, problem: str, new_name: str,
                         renamed_files: Dict[str, str]) -> str:
    """
    Rewrite only the CMakeLists.txt references that must track the renamed
    variant: the JOB_NAME definition and any source-file names that were
    renamed.  A blanket text.replace(problem, new_name) is deliberately avoided
    because it also corrupts unrelated occurrences — e.g. add_test input paths
    like ../inputs/<problem>.toml, which would point at a file that does not
    exist under the variant name.
    """
    # set(JOB_NAME <problem>)  ->  set(JOB_NAME <new_name>)
    text = re.sub(
        rf"(set\s*\(\s*JOB_NAME\s+){re.escape(problem)}(\s*\))",
        rf"\g<1>{new_name}\g<2>",
        text,
    )
    # Rename references to renamed source files (e.g. test<problem>.cpp).
    for old, new in renamed_files.items():
        text = text.replace(old, new)
    return text


_MUPDATES_RE = re.compile(r"\[\s*([0-9.eE+-]+)\s*Mupdates/s\s*\]")


def _parse_mupdates(stdout: str) -> Optional[float]:
    matches = _MUPDATES_RE.findall(stdout)
    return float(matches[-1]) if matches else None