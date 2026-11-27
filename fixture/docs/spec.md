# Inventory pricing and stock specification

This document is the authoritative source for the business rules implemented
in `src/inventory/`. Where code and this document disagree, this document wins.

## Tax

The sales tax rate is **8.25%** (`TAX_RATE` in `src/inventory/config.py`).

Tax is applied to the **post-discount** subtotal. That is, for a line item:

    subtotal   = unit_price * quantity
    discounted = subtotal - (subtotal * discount_pct)
    total      = round(discounted * (1 + TAX_RATE), 2)

A frequent implementation error is multiplying by `TAX_RATE` rather than
`1 + TAX_RATE`, which returns only the tax owed instead of the total due.

## Bulk discount tiers

Discount is determined solely by order quantity:

| Quantity        | Discount |
|-----------------|----------|
| fewer than 10   | 0%       |
| 10 to 49        | 5%       |
| 50 or more      | 10%      |

Note the boundary: a quantity of exactly **10 qualifies** for the 5% tier.

## Reorder rule

A SKU must be reordered when on-hand stock has fallen to **or below** weekly
demand plus the reorder buffer:

    needs_reorder = on_hand <= weekly_demand + REORDER_BUFFER

`REORDER_BUFFER` is **5** units (`src/inventory/config.py`). The comparison is
inclusive; stock exactly at the threshold still triggers a reorder.
