"""Hidden checks for case-study/inventory-report. Writes /logs/verifier/reward.txt (fraction of groups passed)."""
import csv
import json
import os
import random
import subprocess
import tempfile
import unittest
from decimal import ROUND_HALF_UP, Decimal

APP = "/app"
CENT = Decimal("0.01")


def reference(path):
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    spend, subtotal = {}, Decimal(0)
    for row in rows:
        amount = int(row["quantity"]) * Decimal(row["unit_price"])
        subtotal += amount
        spend[row["customer"]] = spend.get(row["customer"], Decimal(0)) + amount
    rate = Decimal(0) if subtotal < 100 else Decimal("0.05") if subtotal <= 500 else Decimal("0.10")
    discount = (subtotal * rate).quantize(CENT, ROUND_HALF_UP)
    top = min(spend, key=lambda c: (-spend[c], c)) if spend else None
    money = lambda v: str(v.quantize(CENT, ROUND_HALF_UP))  # noqa: E731
    return {"orders": len(rows), "subtotal": money(subtotal), "discount": money(discount),
            "total": money(subtotal - discount), "pages": -(-len(rows) // 20), "top_customer": top}


def write_csv(rows):
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["order_id", "customer", "item", "quantity", "unit_price"])
        for i, (customer, item, quantity, price) in enumerate(rows, 1):
            writer.writerow([i, customer, item, quantity, price])
    return handle.name


def run_report(path):
    proc = subprocess.run(["python3", "-m", "inventory.report", path], cwd=APP, capture_output=True, text=True,
                          timeout=30, env={**os.environ, "PYTHONPATH": APP})
    if proc.returncode != 0:
        raise AssertionError(f"report failed: {proc.stderr[-400:]}")
    return json.loads(proc.stdout)


RNG = random.Random(20261222)


class Parsing(unittest.TestCase):
    def test_quoted_commas(self):
        rows = [("Smith, Jones & Co", "bolt, M4", 3, "1.25"), ("Acme", "nut", 2, "0.40"),
                ("Smith, Jones & Co", "washer, 8mm", 10, "0.15")]
        path = write_csv(rows)
        got = run_report(path)
        self.assertEqual(got["orders"], 3)
        self.assertEqual(got["top_customer"], "Smith, Jones & Co")


class Money(unittest.TestCase):
    def test_half_up_rounding(self):
        # subtotal 100.10 -> discount 5.005 -> "5.01" (binary floating point gives "5.00")
        path = write_csv([("A", "x", 1, "100.10")])
        self.assertEqual(run_report(path)["discount"], "5.01")
        # 0.1 + 0.2 style sums: 3 * 0.10 + 7 * 0.35 + 33.33 * 1 ...
        path = write_csv([("A", "x", 1, "1.15"), ("B", "y", 1, "1.15"), ("C", "z", 1, "100.00")])
        got, want = run_report(path), reference(path)
        self.assertEqual((got["discount"], got["total"]), (want["discount"], want["total"]))

    def test_decimal_and_rounding(self):
        rows = [("A", "x", 3, "0.10"), ("B", "y", 7, "0.35"), ("C", "z", 1, "33.33")] + [
            ("D", "w", RNG.randint(1, 9), f"{RNG.randint(1, 999) / 100:.2f}") for _ in range(25)]
        path = write_csv(rows)
        got, want = run_report(path), reference(path)
        for key in ("subtotal", "discount", "total"):
            self.assertEqual(got[key], want[key], key)


class DiscountTiers(unittest.TestCase):
    def test_boundaries(self):
        for amount in ("99.99", "100.00", "500.00", "500.01"):
            path = write_csv([("A", "x", 1, amount)])
            self.assertEqual(run_report(path)["discount"], reference(path)["discount"], amount)


class Pages(unittest.TestCase):
    def test_partial_pages(self):
        for count in (0, 1, 20, 21, 41):
            path = write_csv([("A", "x", 1, "1.00")] * count)
            self.assertEqual(run_report(path)["pages"], -(-count // 20), count)


class SummaryFile(unittest.TestCase):
    def test_summary_written(self):
        with open(f"{APP}/out/summary.json") as handle:
            got = json.load(handle)
        self.assertEqual(got, reference(f"{APP}/data/orders.csv"))


if __name__ == "__main__":
    groups = [Parsing, Money, DiscountTiers, Pages, SummaryFile]
    passed = 0
    for group in groups:
        result = unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromTestCase(group))
        ok = result.wasSuccessful() and result.testsRun > 0
        passed += ok
        print(f"{group.__name__}: {'pass' if ok else 'FAIL'}")
    with open("/logs/verifier/reward.txt", "w") as handle:
        handle.write(f"{passed / len(groups):.2f}\n")
