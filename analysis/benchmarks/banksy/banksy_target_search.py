"""Choose extra BANKSY Leiden resolutions using the observed cluster counts only."""

from decimal import Decimal
from math import isfinite


def _integer(value, field, minimum):
    if type(value) is not int or value < minimum:
        raise ValueError("target_search.{} must be an integer >= {}".format(field, minimum))
    return value


def _positive_number(value, field):
    if isinstance(value, bool):
        raise ValueError("target_search.{} must be a positive finite number".format(field))
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError("target_search.{} must be a positive finite number".format(field))
    if not isfinite(value) or value <= 0:
        raise ValueError("target_search.{} must be a positive finite number".format(field))
    return value


def parse_target_search(value, resolutions):
    """Accept a list of target counts or an inclusive integer range in either direction."""
    if value is None or value is False:
        return None
    if not isinstance(value, dict):
        raise ValueError("clustering.target_search must be a mapping")
    options = {"targets", "min_resolution", "max_resolution", "min_step", "max_extra"}
    unknown = set(value) - options
    if unknown:
        raise ValueError("Unknown target_search settings: {}".format(sorted(unknown)))
    targets = value.get("targets")
    if isinstance(targets, dict) and set(targets) == {"start", "stop"}:
        start = _integer(targets["start"], "targets.start", 1)
        stop = _integer(targets["stop"], "targets.stop", 1)
        step = 1 if stop >= start else -1
        targets = list(range(start, stop + step, step))
    if not isinstance(targets, list) or not targets:
        raise ValueError("target_search.targets needs a list or {start, stop}")
    targets = [_integer(k, "targets", 1) for k in targets]
    if len(set(targets)) != len(targets):
        raise ValueError("target_search.targets contains duplicate counts")
    if not resolutions or not all(isfinite(r) and r > 0 for r in resolutions):
        raise ValueError("Target search needs a finite positive initial resolution grid")
    # On disk the original runner writes resolution directories to 12 significant digits.
    if len({format(r, ".12g") for r in resolutions}) != len(resolutions):
        raise ValueError(
            "Initial resolutions share a BANKSY output directory at 12-digit precision"
        )
    lower = _positive_number(
        value.get("min_resolution", min(0.001, min(resolutions))), "min_resolution"
    )
    upper = _positive_number(
        value.get("max_resolution", max(2.0, max(resolutions))), "max_resolution"
    )
    if lower > min(resolutions) or upper < max(resolutions):
        raise ValueError("target_search bounds must enclose all initial resolutions")
    return {
        "targets": targets,
        "min_resolution": lower,
        "max_resolution": upper,
        "min_step": _positive_number(value.get("min_step", 0.001), "min_step"),
        "max_extra": _integer(value.get("max_extra", 20), "max_extra", 0),
    }


def next_resolution(observed, config):
    """Return one untested resolution. The runner owns the per-graph trial budget."""
    counts = {Decimal(str(r)): set(ks) for r, ks in observed.items()}
    seen = set().union(*counts.values())
    missing = set(config["targets"]) - seen
    if not missing:
        return None
    if not seen or any(not ks for ks in counts.values()):
        raise ValueError(
            "Target search needs at least one observed count per tested resolution"
        )

    grid = sorted(counts)
    lower = Decimal(str(config["min_resolution"]))
    upper = Decimal(str(config["max_resolution"]))
    spacing = Decimal(str(config["min_step"]))
    used_tokens = {format(float(r), ".12g") for r in grid}

    def available(candidate):
        # Round to the same precision as the run directory before testing spacing.
        token = format(float(candidate), ".12g")
        r = Decimal(token)
        if (
            token not in used_tokens
            and lower <= r <= upper
            and all(abs(r - old) >= spacing for old in grid)
        ):
            return float(r)
        return None

    # Probe the relevant exterior bound directly; subsequent bisection fills the gap.
    if min(missing) < min(seen):
        candidate = available(lower)
        if candidate is not None:
            return candidate
    if max(missing) > max(seen):
        candidate = available(upper)
        if candidate is not None:
            return candidate

    intervals = []
    for left, right in zip(grid, grid[1:]):
        midpoint = available((left + right) / 2)
        if midpoint is None:
            continue
        endpoints = counts[left] | counts[right]
        lo, hi = min(endpoints), max(endpoints)
        bracketed = sum(lo < k < hi for k in missing)
        distance = min(max(lo - k, k - hi, 0) for k in missing)
        # Break ties by interval width and then the lower midpoint.
        intervals.append((-bracketed, distance, -(right - left), midpoint))
    if intervals:
        return min(intervals)[-1]

    # Same-count plateaus or reversals can hide a target outside sampled intervals.
    for edge in (lower, upper):
        candidate = available(edge)
        if candidate is not None:
            return candidate
    return None
