The sales report in `/app` is wrong. `python3 -m inventory.report data/orders.csv` must print the summary
described in `/app/docs/SPEC.md`, but its totals, discounts and page counts disagree with the spec.

Fix the package in `/app/inventory` so the report follows the spec for any valid input file (not only the
sample in `data/`). Then write the report for the sample data to `/app/out/summary.json`.

Do not change `docs/SPEC.md` or the data file.
