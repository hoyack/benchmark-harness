"""Stock level checks. Business rules are specified in docs/spec.md."""

from .config import REORDER_BUFFER


def needs_reorder(on_hand, weekly_demand):
    """Return True when the SKU should be reordered."""
    return on_hand < weekly_demand + REORDER_BUFFER
