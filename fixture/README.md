# inventory

Small order-pricing and stock-management package.

- `src/inventory/config.py`  — shared constants
- `src/inventory/pricing.py` — line totals and bulk discount tiers
- `src/inventory/stock.py`   — reorder decisions
- `src/inventory/report.py`  — order summaries

The authoritative business rules live in `docs/spec.md`. Run the suite with
`pytest` from the repository root.
