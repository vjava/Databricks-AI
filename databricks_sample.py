"""
Databricks / PySpark sample.

Creates a small sales DataFrame, runs a few transformations and an
aggregation, and writes the result to a Delta table.

Runs on Databricks (the `spark` session is already defined there) and
locally with PySpark (`pip install pyspark delta-spark`).

Usage:
    python databricks_sample.py
"""

from pyspark.sql import SparkSession, functions as F


CATALOG_TABLE = "default.sales_summary"  # change to e.g. "main.demo.sales_summary"


def get_spark() -> SparkSession:
    """Return the active Spark session (Databricks) or create a local one."""
    return SparkSession.builder.appName("databricks-sample").getOrCreate()


def build_sales_df(spark: SparkSession):
    """Create a small in-memory sales DataFrame."""
    rows = [
        ("2026-01-05", "North", "Laptop", 1, 1200.0),
        ("2026-01-06", "South", "Phone", 2, 650.0),
        ("2026-01-06", "North", "Phone", 1, 650.0),
        ("2026-01-07", "East", "Tablet", 3, 400.0),
        ("2026-01-08", "West", "Laptop", 2, 1150.0),
        ("2026-01-09", "South", "Tablet", 1, 420.0),
    ]
    columns = ["order_date", "region", "product", "quantity", "unit_price"]
    return (
        spark.createDataFrame(rows, columns)
        .withColumn("order_date", F.to_date("order_date"))
        .withColumn("revenue", F.round(F.col("quantity") * F.col("unit_price"), 2))
    )


def summarize(df):
    """Aggregate revenue by region and product."""
    return (
        df.groupBy("region", "product")
        .agg(
            F.sum("quantity").alias("units_sold"),
            F.sum("revenue").alias("total_revenue"),
            F.avg("unit_price").alias("avg_unit_price"),
        )
        .orderBy(F.desc("total_revenue"))
    )


def write_delta(df, table_name: str) -> None:
    """Overwrite a managed Delta table with the summary."""
    (
        df.write.format("delta")
        .mode("overwrite")
        .saveAsTable(table_name)
    )


def main() -> None:
    spark = get_spark()

    sales = build_sales_df(spark)
    print("Raw sales:")
    sales.show(truncate=False)

    summary = summarize(sales)
    print("Summary by region and product:")
    summary.show(truncate=False)

    write_delta(summary, CATALOG_TABLE)
    print(f"Wrote {summary.count()} rows to Delta table {CATALOG_TABLE}")

    # Read it back to confirm the write.
    spark.table(CATALOG_TABLE).orderBy(F.desc("total_revenue")).show(truncate=False)


if __name__ == "__main__":
    main()
