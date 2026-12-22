import json
import sys

from .parser import read_rows
from .pricing import discount_rate, money, subtotal

ROWS_PER_PAGE = 20


def pages(count):
    return count // ROWS_PER_PAGE


def top_customer(rows):
    spend = {}
    for r in rows:
        spend[r.customer] = spend.get(r.customer, 0) + r.quantity * r.unit_price
    return max(sorted(spend), key=lambda c: spend[c]) if spend else None


def summarize(path):
    rows = read_rows(path)
    sub = subtotal(rows)
    disc = sub * discount_rate(sub)
    return {"orders": len(rows), "subtotal": money(sub), "discount": money(disc), "total": money(sub - disc),
            "pages": pages(len(rows)), "top_customer": top_customer(rows)}


if __name__ == "__main__":
    print(json.dumps(summarize(sys.argv[1])))
