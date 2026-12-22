def subtotal(rows):
    return sum(r.quantity * r.unit_price for r in rows)


def discount_rate(amount):
    if amount < 100:
        return 0.0
    if amount < 500:
        return 0.05
    return 0.10


def money(value):
    return f"{value:.2f}"
