"""Line-item pricing. Business rules are specified in docs/spec.md."""

from .config import TAX_RATE


def line_total(unit_price, quantity, discount_pct=0.0):
    """Return the tax-inclusive total for a single line item."""
    subtotal = unit_price * quantity
    discount = subtotal * discount_pct
    return round((subtotal - discount) * TAX_RATE, 2)


def bulk_discount(quantity):
    """Return the bulk discount fraction for a given order quantity."""
    if quantity >= 50:
        return 0.10
    if quantity > 10:
        return 0.05
    return 0.0
