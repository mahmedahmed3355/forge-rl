from dataclasses import dataclass


@dataclass
class Row:
    order_id: str
    customer: str
    item: str
    quantity: int
    unit_price: float


def read_rows(path):
    rows = []
    with open(path) as handle:
        lines = handle.read().splitlines()
    for line in lines[1:]:
        if not line.strip():
            continue
        order_id, customer, item, quantity, unit_price = line.split(",")
        rows.append(Row(order_id, customer.strip('"'), item.strip('"'), int(quantity), float(unit_price)))
    return rows
