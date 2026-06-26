from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional


class StudyResults:
    """
    Loads and slices the JSON produced by Study.run_all().

    Each record in the JSON has the shape:
        {
            "combo_label": "VODE__rtol1e-02__atol_x1e+00",
            "axes": {"integrator": "VODE", "rtol": "rtol1e-02", "atol_scale": "atol_x1e+00"},
            "status": "success",
            "mean": 1.23,
            "min": 1.20,
            "max": 1.25,
            "stdev": 0.02,
            "mupdates": [...],
            "params": {...},
        }

    Usage
    -----
    >>> sr = StudyResults.load("path/to/study_photochem_integ_results.json")
    >>> sr.axis_names
    ['integrator', 'rtol', 'atol_scale']
    >>> sr.axis_values("integrator")
    ['Rosenbrock0', 'Rosenbrock1', ..., 'VODE']
    >>> rows = sr.slice(integrator="VODE")
    >>> grid, row_vals, col_vals = sr.pivot("rtol", "atol_scale", metric="mean")
    """

    def __init__(self, records: List[Dict[str, Any]]) -> None:
        self._records = records


    @classmethod
    def load(cls, path: str | Path) -> "StudyResults":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Results file not found: {path}")
        records = json.loads(path.read_text())
        if not isinstance(records, list):
            raise ValueError(f"Expected a JSON array in {path}, got {type(records).__name__}")
        return cls(records)

    @property
    def records(self) -> List[Dict[str, Any]]:
        """All records, including failed ones."""
        return list(self._records)

    @property
    def successful(self) -> List[Dict[str, Any]]:
        """Records where status == 'success'."""
        return [r for r in self._records if r.get("status") == "success"]

    @property
    def axis_names(self) -> List[str]:
        """Ordered list of axis names, derived from the first successful record."""
        for r in self._records:
            if "axes" in r:
                return list(r["axes"].keys())
        return []


    def axis_values(self, axis: str) -> List[str]:
        """
        Sorted unique label values along the named axis, in the order they
        first appear in the results (preserves sweep order).
        """
        seen: list[str] = []
        for r in self._records:
            val = r.get("axes", {}).get(axis)
            if val is not None and val not in seen:
                seen.append(val)
        return seen


    def slice(self, **axis_filters: str) -> List[Dict[str, Any]]:
        """
        Return records whose axes match all supplied key=value filters.

        Example
        -------
        >>> sr.slice(integrator="VODE", rtol="rtol1e-02")
        """
        result = []
        for r in self._records:
            axes = r.get("axes", {})
            if all(axes.get(k) == v for k, v in axis_filters.items()):
                result.append(r)
        return result


    def series(
        self,
        sweep_axis: str,
        metric: str = "mean",
        **axis_filters: str,
    ):
        """
        Extract a 1-D metric series along `sweep_axis`, with all other axes
        pinned via keyword filters.

        Returns
        -------
        labels : list[str]
            Ordered label values of `sweep_axis` (preserves sweep order).
        values : list[float | None]
            Metric value for each label; None where the combination is
            missing or failed.

        Example
        -------
        >>> labels, values = sr.series(
        ...     "rtol", metric="mean",
        ...     integrator="VODE", atol_scale="atol_x1e+00"
        ... )
        >>> plt.plot(labels, values)
        """
        labels = self.axis_values(sweep_axis)
        lookup: Dict[str, Any] = {}
        for r in self.slice(**axis_filters):
            lbl = r.get("axes", {}).get(sweep_axis)
            if lbl is not None and r.get("status") == "success":
                lookup[lbl] = r.get(metric)
        values = [lookup.get(lbl) for lbl in labels]
        return labels, values


    def pivot(
        self,
        row_axis: str,
        col_axis: str,
        metric: str = "mean",
        **axis_filters: str,
    ):
        """
        Build a 2-D grid of `metric` values with `row_axis` along rows and
        `col_axis` along columns.  Any additional axes must be pinned via
        keyword filters (e.g. ``integrator="VODE"``).

        Returns
        -------
        grid : list[list[float | None]]
            grid[i][j] is the metric value for row_vals[i], col_vals[j].
            None where the combination is missing or failed.
        row_vals : list[str]
            Ordered row labels (values of row_axis).
        col_vals : list[str]
            Ordered column labels (values of col_axis).

        Example
        -------
        >>> grid, rows, cols = sr.pivot("rtol", "atol_scale", integrator="VODE")
        >>> import numpy as np
        >>> arr = np.array([[v if v is not None else float("nan") for v in row] for row in grid])
        """
        rows = self.axis_values(row_axis)
        cols = self.axis_values(col_axis)

        # Index the filtered records by (row_val, col_val).
        lookup: Dict[tuple, Any] = {}
        for r in self.slice(**axis_filters):
            rv = r.get("axes", {}).get(row_axis)
            cv = r.get("axes", {}).get(col_axis)
            if rv is None or cv is None:
                continue
            if r.get("status") == "success":
                lookup[(rv, cv)] = r.get(metric)

        grid = [
            [lookup.get((rv, cv)) for cv in cols]
            for rv in rows
        ]
        return grid, rows, cols
