"""Order summary reporting."""

from .config import CURRENCY
from .pricing import bulk_discount, line_total
from .stock import needs_reorder


def order_summary(items):
    """Summarise an order: grand total plus the SKUs needing reorder."""
    total = 0.0
    flagged = []
    for item in items:
        discount = bulk_discount(item["quantity"])
        total += line_total(item["unit_price"], item["quantity"], discount)
        if needs_reorder(item["on_hand"], item["weekly_demand"]):
            flagged.append(item["sku"])
    return {"total": round(total, 2), "currency": CURRENCY, "reorder": flagged}
