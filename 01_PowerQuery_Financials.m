// Home > Transform Data > New Source > Blank Query > Advanced Editor > paste this.
// Rename the query to: Financials
// Change the file path to where your "Financial Sample.xlsx" is saved.
let
    Source  = Excel.Workbook(File.Contents("C:\path\Financial Sample.xlsx"), null, true),
    Data    = Source{[Item = "financials", Kind = "Table"]}[Data],

    // The Microsoft sample has stray spaces in some column names, so trim them all
    Trimmed = Table.TransformColumnNames(Data, Text.Trim),

    // "Sales" in this dataset is net sales; rename it so it is not confused with Gross Sales
    Renamed = Table.RenameColumns(Trimmed, {{"Sales", "Net Sales (Source)"}}, MissingField.Ignore),

    Typed   = Table.TransformColumnTypes(Renamed, {
        {"Segment", type text}, {"Country", type text}, {"Product", type text},
        {"Discount Band", type text}, {"Units Sold", type number},
        {"Manufacturing Price", Currency.Type}, {"Sale Price", Currency.Type},
        {"Gross Sales", Currency.Type}, {"Discounts", Currency.Type},
        {"Net Sales (Source)", Currency.Type}, {"COGS", Currency.Type},
        {"Profit", Currency.Type}, {"Date", type date}, {"Year", Int64.Type}})
in
    Typed
