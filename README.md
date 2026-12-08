# Corporate Financial & Margin Performance Dashboard (Power BI)

Tools: Power BI Desktop (Windows), DAX, Power Query.
Dataset: Microsoft "Financial Sample" (Financial Sample.xlsx).

A .pbix file cannot be generated outside Power BI Desktop, so this package contains
all the code. Follow the steps in order:

1. Open Power BI Desktop and load the data: edit the file path in `01_PowerQuery_Financials.m`
   and paste it into Transform Data > Advanced Editor. Name the query `Financials`.
2. Run `02_Measures_Table_and_Date_Table.dax`, then link Financials[Date] to Date[Date].
3. Add `03_Core_Measures.dax` (Gross Profit %, COGS Ratio, Segment Margin and more).
4. Add `04_Budget_and_Variance.dax` (budget is assumed: last year x growth target).
5. Add `05_Waterfall.dax` and build the waterfall chart.
6. Add `06_Scenario_Forecast.dax` and put each scenario table's Value column in a slicer.
7. Arrange visuals using `07_Dashboard_Layout.md`.

Put every measure in the `_Measures` table, not in Financials, because names like
[COGS] and [Gross Sales] would clash with the column names.

The code was not run inside Power BI. If any measure shows an error, copy the
message and check the table and column names against your model.
