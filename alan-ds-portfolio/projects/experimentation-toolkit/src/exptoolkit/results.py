"""Typed result object returned by every statistical test in the toolkit."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np


class DesignError(ValueError):
    """Raised when a requested analysis is statistically invalid for the design (a refusal)."""


def to_jsonable(o):
    """Recursively convert numpy scalars/arrays to Python types; NaN/inf become None."""
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return None if math.isnan(v) or math.isinf(v) else v
    if isinstance(o, np.ndarray):
        return to_jsonable(o.tolist())
    return o


@dataclass
class StatResult:
    """Outcome of one hypothesis test.

    ``estimate`` is always treatment minus control (or the named ratio) on the scale given by
    ``estimand``; ``assumptions`` maps a check name to ``{"passed": bool, "detail": str}``.
    """

    test: str
    estimand: str
    estimate: float
    ci_low: float | None
    ci_high: float | None
    p_value: float | None
    statistic: float | None = None
    df: float | None = None
    alpha: float = 0.05
    n: dict = field(default_factory=dict)
    assumptions: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    details: dict = field(default_factory=dict)

    def check(self, name: str, passed: bool, detail: str, warning: str | None = None) -> None:
        """Record an assumption check; a failed check with a warning message adds the warning."""
        self.assumptions[name] = {"passed": bool(passed), "detail": detail}
        if not passed and warning:
            self.warnings.append(warning)

    @property
    def significant(self) -> bool:
        """True when the p-value is below alpha (unadjusted)."""
        return self.p_value is not None and not math.isnan(self.p_value) and self.p_value < self.alpha

    @property
    def ci_excludes_zero(self) -> bool:
        """True when the CI lies entirely on one side of the null value 0."""
        if self.ci_low is None or self.ci_high is None:
            return False
        return self.ci_low > 0 or self.ci_high < 0

    def as_dict(self) -> dict:
        """JSON-safe dictionary (NaN/inf become None)."""
        return to_jsonable(asdict(self))
