"""What counts as a blank identifier, shared by every entry point."""

import math
from typing import Any, List

# Empty text, and how a missing value reads once NumPy or `str` has turned it into
# text, as in `np.array(["p1", np.nan])` or `df["id"].astype(str)`.
_BLANK_TEXT = frozenset({"", "nan", "None", "<NA>", "NaT"})


def is_blank_id(value: Any) -> bool:
    """True for None, NaN, pandas NA or NaT, and text that stands for them."""
    if value is None or type(value).__name__ in ("NAType", "NaTType"):
        return True
    if isinstance(value, str):
        return value.strip() in _BLANK_TEXT
    try:
        return math.isnan(value)
    except (TypeError, ValueError, OverflowError):
        return False


def id_strings(ids: Any, name: str = "cluster_ids") -> List[str]:
    """Ids as strings; a blank one raises, because blanks would share one cluster."""
    values = list(ids)
    blank = [row for row, value in enumerate(values) if is_blank_id(value)]
    if blank:
        raise ValueError(
            f"{name} must be non-empty and non-missing, but {len(blank)} of "
            f"{len(values)} rows are blank (first: row {blank[0]}). They would be "
            "read as one cluster. Give each row its prompt id, or an id of its own "
            "if it is independent of the others."
        )
    return [str(value) for value in values]
