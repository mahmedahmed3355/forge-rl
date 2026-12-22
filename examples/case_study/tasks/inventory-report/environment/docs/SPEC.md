# Sales report specification

Input: a CSV file with a header `order_id,customer,item,quantity,unit_price`. Fields may be quoted with `"`;
a quoted field may contain commas. `unit_price` is a decimal number with at most 2 decimals.

Output (stdout): one JSON object with exactly these keys:

* `orders`: number of data rows.
* `subtotal`: sum of `quantity * unit_price` over all rows.
* `discount`: by subtotal tier, applied to the whole subtotal:
  * subtotal below 100.00: 0%
  * 100.00 up to and including 500.00: 5%
  * above 500.00: 10%
* `total`: `subtotal - discount`.
* `pages`: pages needed to print one row per line, 20 rows per page (0 rows -> 0 pages).
* `top_customer`: the customer with the highest spend (`quantity * unit_price`); ties -> alphabetically first.

Money values are strings with exactly two decimals, computed with decimal arithmetic and rounded half up
(`"12.35"`), never binary floating point.
