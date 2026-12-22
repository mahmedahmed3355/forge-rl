#!/bin/bash
set -euo pipefail
cd /app
cat > inventory/parser.py <<'PY'
import csv
from dataclasses import dataclass
from decimal import Decimal


@dataclass
class Row:
    order_id: str
    customer: str
    item: str
    quantity: int
    unit_price: Decimal


def read_rows(path):
    with open(path, newline="") as handle:
        return [Row(r["order_id"], r["customer"], r["item"], int(r["quantity"]), Decimal(r["unit_price"]))
                for r in csv.DictReader(handle)]
PY
cat > inventory/pricing.py <<'PY'
from decimal import ROUND_HALF_UP, Decimal

CENT = Decimal("0.01")


def subtotal(rows):
    return sum((r.quantity * r.unit_price for r in rows), Decimal(0))


def discount_rate(amount):
    if amount < 100:
        return Decimal(0)
    if amount <= 500:
        return Decimal("0.05")
    return Decimal("0.10")


def money(value):
    return str(Decimal(value).quantize(CENT, ROUND_HALF_UP))
PY
sed -i 's|    return count // ROWS_PER_PAGE|    return -(-count // ROWS_PER_PAGE)|' inventory/report.py
sed -i 's|    disc = sub \* discount_rate(sub)|    disc = (sub * discount_rate(sub)).quantize(Decimal("0.01"), ROUND_HALF_UP)|' inventory/report.py
sed -i 's|^import sys$|import sys\nfrom decimal import ROUND_HALF_UP, Decimal|' inventory/report.py
sed -i 's|        spend\[r.customer\] = spend.get(r.customer, 0) + r.quantity \* r.unit_price|        spend[r.customer] = spend.get(r.customer, Decimal(0)) + r.quantity * r.unit_price|' inventory/report.py
mkdir -p out
python3 -m inventory.report data/orders.csv > out/summary.json
