from inventory.stock import needs_reorder


def test_reorder_at_threshold_is_inclusive():
    # on_hand 15 == weekly_demand 10 + buffer 5 -> must reorder
    assert needs_reorder(15, 10) is True


def test_no_reorder_above_threshold():
    assert needs_reorder(16, 10) is False
