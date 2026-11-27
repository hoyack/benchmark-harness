from inventory.pricing import bulk_discount, line_total


def test_line_total_without_discount():
    # subtotal 200.00, no discount -> 200.00 * 1.0825
    assert line_total(20.00, 10) == 216.50


def test_line_total_with_discount():
    # subtotal 400.00, 5% off -> 380.00 * 1.0825
    assert line_total(20.00, 20, 0.05) == 411.35


def test_bulk_discount_tiers():
    assert bulk_discount(9) == 0.0
    assert bulk_discount(10) == 0.05
    assert bulk_discount(49) == 0.05
    assert bulk_discount(50) == 0.10
