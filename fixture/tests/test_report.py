from inventory.report import order_summary


def test_order_summary():
    items = [
        {
            "sku": "A",
            "unit_price": 20.00,
            "quantity": 20,
            "on_hand": 15,
            "weekly_demand": 10,
        }
    ]
    assert order_summary(items) == {
        "total": 411.35,
        "currency": "USD",
        "reorder": ["A"],
    }
