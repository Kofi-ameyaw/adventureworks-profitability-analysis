# Data

The analysis runs on `AdventureWorks.csv`, a bike-sales extract from Microsoft's publicly available **AdventureWorksDW** sample data warehouse. The file is not bundled in this repository because of its size; it contains no real customer information.

## How to obtain it

The extract was produced from a SQL Server view joining the relevant fact and dimension tables and filtering to bike products. To reproduce it, load the AdventureWorksDW sample database (available from Microsoft's official SQL Server samples) and export the joined sales view to CSV, or substitute any equivalent AdventureWorksDW bike-sales export.

Place the resulting file at the repository root as `data/AdventureWorks.csv`, then run the analysis (see the main README).

## Key columns used

- **Sales & cost:** OrderQuantity, UnitPrice, DiscountAmount, TotalProductCost, SalesAmount
- **Time:** OrderDate, MonthNumberOfYear, EnglishMonthName, CalendarQuarter, CalendarYear
- **Geography:** SalesTerritoryRegion, SalesTerritoryCountry
- **Product:** EnglishProductName, ModelName, EnglishProductSubcategoryName, StandardCost, ListPrice, Color, Size, Weight
- **Customer demographics:** Gender, YearlyIncome, EnglishEducation, EnglishOccupation

The derived metric `ProfitMargin = (SalesAmount - TotalProductCost) / SalesAmount` is computed in the analysis script.
