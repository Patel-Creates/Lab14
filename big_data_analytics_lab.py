"""
============================================================
 BIG DATA ANALYTICS LAB
 Optimize Business Processes Using Big Data Analytics
------------------------------------------------------------
 Full PySpark walkthrough on a simulated retail dataset.
 Covers: Descriptive, Diagnostic, Advanced (Window Fns),
 Predictive (RFM), Customer Segmentation, Anomaly Detection,
 and Parquet output + all 7 bonus exercises.
============================================================
"""

import os
from 
pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.sql.types import (
    StructType, StructField, IntegerType, StringType, DoubleType
)

# ------------------------------------------------------------
# ENV SETUP (matches the prerequisites in the lab doc)
# ------------------------------------------------------------
os.environ.setdefault(
    "JAVA_TOOL_OPTIONS",
    "--add-opens=java.base/javax.security.auth=ALL-UNNAMED",
)

# ------------------------------------------------------------
# SPARK SESSION
# ------------------------------------------------------------
spark = (
    SparkSession.builder
    .appName("BigDataAnalyticsLab")
    .master("local[*]")
    .config("spark.sql.shuffle.partitions", "4")  # small dataset, fewer partitions
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")

def banner(title):
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)

# ------------------------------------------------------------
# DATASET — Simulated retail transactions across regions
# ------------------------------------------------------------
transactions = [
    (1,  "T001", "Alice",   "North", "Electronics", 899.99, 2, "2024-01-05 10:30:00", "credit_card"),
    (2,  "T002", "Bob",     "South", "Clothing",     45.00, 3, "2024-01-06 11:00:00", "cash"),
    (3,  "T003", "Charlie", "East",  "Electronics", 199.50, 1, "2024-01-06 14:20:00", "debit_card"),
    (4,  "T004", "Alice",   "North", "Food",          12.50, 5, "2024-01-07 09:15:00", "cash"),
    (5,  "T005", "David",   "West",  "Electronics", 450.00, 1, "2024-01-08 16:45:00", "credit_card"),
    (6,  "T006", "Eve",     "South", "Food",          22.00, 4, "2024-01-08 18:00:00", "credit_card"),
    (7,  "T007", "Frank",   "North", "Clothing",     75.00, 2, "2024-01-09 13:30:00", "debit_card"),
    (8,  "T008", "Grace",   "East",  "Food",          33.00, 3, "2024-01-10 10:00:00", "cash"),
    (9,  "T009", "Heidi",   "West",  "Electronics", 600.00, 1, "2024-02-01 12:00:00", "credit_card"),
    (10, "T010", "Ivan",    "South", "Clothing",    110.00, 2, "2024-02-02 15:30:00", "debit_card"),
    (11, "T011", "Alice",   "North", "Electronics", 250.00, 1, "2024-02-03 09:00:00", "credit_card"),
    (12, "T012", "Bob",     "South", "Food",         18.00, 6, "2024-02-04 17:00:00", "cash"),
    (13, "T013", "Charlie", "East",  "Clothing",     95.00, 1, "2024-02-05 11:45:00", "credit_card"),
    (14, "T014", "David",   "West",  "Food",          8.50, 2, "2024-02-06 08:30:00", "debit_card"),
    (15, "T015", "Eve",     "South", "Electronics", 320.00, 1, "2024-02-07 14:00:00", "credit_card"),
    (16, "T016", "Frank",   "North", "Food",         55.00, 3, "2024-03-01 10:15:00", "cash"),
    (17, "T017", "Grace",   "East",  "Electronics", 780.00, 2, "2024-03-02 16:00:00", "credit_card"),
    (18, "T018", "Heidi",   "West",  "Clothing",    200.00, 1, "2024-03-03 12:30:00", "debit_card"),
    (19, "T019", "Ivan",    "South", "Food",         40.00, 5, "2024-03-04 09:45:00", "cash"),
    (20, "T020", "Alice",   "North", "Electronics", 999.99, 1, "2024-03-05 11:00:00", "credit_card"),
]

schema = StructType([
    StructField("id",             IntegerType(), True),
    StructField("transaction_id", StringType(),  True),
    StructField("customer",       StringType(),  True),
    StructField("region",         StringType(),  True),
    StructField("category",       StringType(),  True),
    StructField("unit_price",     DoubleType(),  True),
    StructField("quantity",       IntegerType(), True),
    StructField("timestamp",      StringType(),  True),
    StructField("payment_method", StringType(),  True),
])

df = spark.createDataFrame(transactions, schema=schema)

# Add core derived columns we'll reuse everywhere
df = (
    df.withColumn("timestamp", F.to_timestamp("timestamp"))
      .withColumn("revenue", F.round(F.col("unit_price") * F.col("quantity"), 2))
      .withColumn("year",    F.year("timestamp"))
      .withColumn("month",   F.month("timestamp"))
      .withColumn("day",     F.dayofmonth("timestamp"))
      .withColumn("hour",    F.hour("timestamp"))
      .withColumn("day_of_week", F.dayofweek("timestamp"))
)

df.cache()

banner("DATASET PREVIEW")
df.show(truncate=False)
print(f"Total transactions: {df.count()}")
print(f"Total revenue: ${df.agg(F.sum('revenue')).collect()[0][0]:,.2f}")

# ============================================================
# PART 1 — DESCRIPTIVE ANALYTICS (what happened?)
# ============================================================
banner("PART 1 — DESCRIPTIVE ANALYTICS")

print("\n-- Summary stats on numeric columns --")
df.select("unit_price", "quantity", "revenue").describe().show()

print("\n-- Revenue by Category --")
(df.groupBy("category")
   .agg(
       F.round(F.sum("revenue"), 2).alias("total_revenue"),
       F.count("*").alias("txn_count"),
       F.round(F.avg("revenue"), 2).alias("avg_revenue"),
   )
   .orderBy(F.desc("total_revenue"))
   .show())

print("\n-- Revenue by Region --")
(df.groupBy("region")
   .agg(
       F.round(F.sum("revenue"), 2).alias("total_revenue"),
       F.countDistinct("customer").alias("unique_customers"),
       F.count("*").alias("txn_count"),
   )
   .orderBy(F.desc("total_revenue"))
   .show())

# ============================================================
# PART 2 — DIAGNOSTIC ANALYTICS (why did it happen?)
# ============================================================
banner("PART 2 — DIAGNOSTIC ANALYTICS")

print("\n-- Drill-down: Revenue by Region × Category --")
(df.groupBy("region", "category")
   .agg(F.round(F.sum("revenue"), 2).alias("total_revenue"))
   .orderBy("region", F.desc("total_revenue"))
   .show())

print("\n-- Pivot: Category revenue across Regions --")
(df.groupBy("category")
   .pivot("region")
   .agg(F.round(F.sum("revenue"), 2))
   .na.fill(0)
   .show())

print("\n-- Monthly revenue trend --")
(df.groupBy("year", "month")
   .agg(
       F.round(F.sum("revenue"), 2).alias("monthly_revenue"),
       F.count("*").alias("txn_count"),
   )
   .orderBy("year", "month")
   .show())

print("\n-- Payment method breakdown --")
(df.groupBy("payment_method")
   .agg(
       F.count("*").alias("txn_count"),
       F.round(F.sum("revenue"), 2).alias("total_revenue"),
       F.round(F.avg("revenue"), 2).alias("avg_revenue"),
   )
   .orderBy(F.desc("total_revenue"))
   .show())

# ============================================================
# PART 3 — ADVANCED ANALYTICS (window functions)
# ============================================================
banner("PART 3 — ADVANCED ANALYTICS (Window Functions)")

# Rank customers by total spend
customer_spend = (
    df.groupBy("customer")
      .agg(F.round(F.sum("revenue"), 2).alias("total_spent"))
)
w_rank = Window.orderBy(F.desc("total_spent"))
print("\n-- Customers ranked by total spend --")
(customer_spend
    .withColumn("rank",    F.rank().over(w_rank))
    .withColumn("quartile", F.ntile(4).over(w_rank))
    .show())

# Running total of revenue per customer (ordered by time)
w_running = Window.partitionBy("customer").orderBy("timestamp")
print("\n-- Running total of revenue per customer --")
(df.withColumn("running_total",
               F.round(F.sum("revenue").over(w_running), 2))
   .select("customer", "timestamp", "revenue", "running_total")
   .orderBy("customer", "timestamp")
   .show(truncate=False))

# Rank transactions within each region by revenue
w_region = Window.partitionBy("region").orderBy(F.desc("revenue"))
print("\n-- Top transactions within each region --")
(df.withColumn("region_rank", F.rank().over(w_region))
   .filter(F.col("region_rank") <= 2)
   .select("region", "region_rank", "customer", "category", "revenue")
   .orderBy("region", "region_rank")
   .show())

# ============================================================
# PART 4 — PREDICTIVE FEATURE ENGINEERING (RFM)
# ============================================================
banner("PART 4 — PREDICTIVE FEATURE ENGINEERING (RFM)")

# Reference date = max date in dataset + 1 day (so recency is never 0)
ref_date = df.agg(F.max("timestamp")).collect()[0][0]
print(f"Reference date for RFM: {ref_date}")

rfm = (
    df.groupBy("customer")
      .agg(
          F.datediff(F.lit(ref_date), F.max("timestamp")).alias("recency_days"),
          F.count("*").alias("frequency"),
          F.round(F.sum("revenue"), 2).alias("monetary"),
      )
)

# Score each R/F/M 1–4 using ntile (4 = best)
w_r = Window.orderBy(F.asc("recency_days"))   # lower recency = better
w_f = Window.orderBy(F.desc("frequency"))     # higher freq   = better
w_m = Window.orderBy(F.desc("monetary"))      # higher $      = better

rfm_scored = (
    rfm.withColumn("R_score", F.ntile(4).over(w_r))
       .withColumn("F_score", F.ntile(4).over(w_f))
       .withColumn("M_score", F.ntile(4).over(w_m))
       .withColumn("RFM_score", F.col("R_score") + F.col("F_score") + F.col("M_score"))
)

print("\n-- RFM features + scores --")
rfm_scored.orderBy(F.desc("RFM_score")).show()

# Extra ML-friendly features on the transaction level
features = (
    df.withColumn("is_weekend",     F.when(F.col("day_of_week").isin(1, 7), 1).otherwise(0))
      .withColumn("is_high_value",  F.when(F.col("revenue") > 500, 1).otherwise(0))
      .withColumn("is_electronics", F.when(F.col("category") == "Electronics", 1).otherwise(0))
)
print("\n-- Transaction-level ML features --")
features.select(
    "transaction_id", "customer", "revenue",
    "hour", "day_of_week", "is_weekend",
    "is_high_value", "is_electronics"
).show()

# ============================================================
# PART 5 — USE CASE: CUSTOMER SEGMENTATION
# ============================================================
banner("PART 5 — USE CASE: CUSTOMER SEGMENTATION")

segmented = rfm_scored.withColumn(
    "segment",
    F.when(F.col("RFM_score") >= 10, "Champions")
     .when((F.col("RFM_score") >= 8) & (F.col("RFM_score") < 10), "Loyal")
     .when((F.col("RFM_score") >= 6) & (F.col("RFM_score") < 8), "Potential")
     .when((F.col("RFM_score") >= 4) & (F.col("RFM_score") < 6), "Needs Attention")
     .otherwise("At Risk")
)

print("\n-- Customers with segment labels --")
segmented.orderBy(F.desc("RFM_score")).show()

print("\n-- Segment size + avg monetary value --")
(segmented.groupBy("segment")
   .agg(
       F.count("*").alias("num_customers"),
       F.round(F.avg("monetary"), 2).alias("avg_monetary"),
   )
   .orderBy(F.desc("avg_monetary"))
   .show())

# ============================================================
# PART 6 — USE CASE: ANOMALY DETECTION (z-score)
# ============================================================
banner("PART 6 — USE CASE: ANOMALY DETECTION (Z-Score)")

stats = df.agg(
    F.avg("revenue").alias("mean_rev"),
    F.stddev("revenue").alias("std_rev"),
).collect()[0]
mean_rev, std_rev = stats["mean_rev"], stats["std_rev"]
print(f"Mean revenue: ${mean_rev:,.2f}  |  Std dev: ${std_rev:,.2f}")

anomalies = (
    df.withColumn("z_score", F.round((F.col("revenue") - F.lit(mean_rev)) / F.lit(std_rev), 2))
      .withColumn("is_anomaly", F.when(F.abs(F.col("z_score")) > 2, 1).otherwise(0))
)

print("\n-- Anomalous transactions (|z| > 2) --")
(anomalies.filter(F.col("is_anomaly") == 1)
          .select("transaction_id", "customer", "region", "category",
                  "revenue", "z_score")
          .orderBy(F.desc("z_score"))
          .show())

print(f"\nTotal anomalies flagged at 2σ: "
      f"{anomalies.filter(F.col('is_anomaly') == 1).count()}")

# ============================================================
# PART 7 — DATA ENGINEERING: PARQUET OUTPUT
# ============================================================
banner("PART 7 — DATA ENGINEERING (Parquet Output)")

output_dir = "output"
os.makedirs(output_dir, exist_ok=True)

(df.write.mode("overwrite")
   .partitionBy("region")
   .parquet(f"{output_dir}/transactions_parquet"))

(segmented.write.mode("overwrite")
          .parquet(f"{output_dir}/customer_segments_parquet"))

(anomalies.write.mode("overwrite")
          .parquet(f"{output_dir}/anomalies_parquet"))

print(f"Parquet files written to ./{output_dir}/")
print(" - transactions_parquet (partitioned by region)")
print(" - customer_segments_parquet")
print(" - anomalies_parquet")

# Quick read-back to prove it works
print("\n-- Read-back sample from transactions_parquet --")
spark.read.parquet(f"{output_dir}/transactions_parquet").show(5)

# ============================================================
# BONUS EXERCISES (all 7)
# ============================================================
banner("BONUS 1 — revenue_per_unit + most expensive category per region")

per_unit = df.withColumn("revenue_per_unit", F.round(F.col("revenue") / F.col("quantity"), 2))
w_region_price = Window.partitionBy("region").orderBy(F.desc("revenue_per_unit"))

(per_unit
    .withColumn("rnk", F.rank().over(w_region_price))
    .filter(F.col("rnk") == 1)
    .select("region", "category", "revenue_per_unit")
    .show())

banner("BONUS 2 — credit_card vs cash: avg revenue")

(df.filter(F.col("payment_method").isin("credit_card", "cash"))
   .groupBy("payment_method")
   .agg(
       F.count("*").alias("txn_count"),
       F.round(F.avg("revenue"), 2).alias("avg_revenue"),
       F.round(F.sum("revenue"), 2).alias("total_revenue"),
   )
   .show())

banner("BONUS 3 — prev_transaction_revenue using F.lag()")

w_lag = Window.partitionBy("customer").orderBy("timestamp")
(df.withColumn("prev_transaction_revenue", F.lag("revenue").over(w_lag))
   .select("customer", "timestamp", "revenue", "prev_transaction_revenue")
   .orderBy("customer", "timestamp")
   .show(truncate=False))

banner("BONUS 4 — high_quantity flag vs payment method")

high_qty = df.withColumn("high_quantity", F.when(F.col("quantity") > 3, 1).otherwise(0))

print("\n-- Crosstab: high_quantity vs payment_method --")
high_qty.crosstab("high_quantity", "payment_method").show()

print("\n-- % high-quantity orders by payment method --")
(high_qty.groupBy("payment_method")
   .agg(
       F.count("*").alias("txn_count"),
       F.sum("high_quantity").alias("high_qty_count"),
       F.round(F.avg("high_quantity") * 100, 1).alias("pct_high_qty"),
   )
   .orderBy(F.desc("pct_high_qty"))
   .show())

banner("BONUS 5 — Adjusted RFM thresholds")

# Stricter thresholds: narrower Champions band, wider At Risk
segmented_v2 = rfm_scored.withColumn(
    "segment_v2",
    F.when(F.col("RFM_score") >= 11, "Champions")
     .when((F.col("RFM_score") >= 9)  & (F.col("RFM_score") < 11), "Loyal")
     .when((F.col("RFM_score") >= 7)  & (F.col("RFM_score") < 9),  "Potential")
     .when((F.col("RFM_score") >= 5)  & (F.col("RFM_score") < 7),  "Needs Attention")
     .otherwise("At Risk")
)

print("\n-- Original segment sizes --")
segmented.groupBy("segment").count().orderBy(F.desc("count")).show()

print("\n-- Adjusted segment sizes --")
segmented_v2.groupBy("segment_v2").count().orderBy(F.desc("count")).show()

banner("BONUS 6 — Anomaly detection at 1.5σ vs 2σ")

anomalies_15 = df.withColumn(
    "z_score", F.round((F.col("revenue") - F.lit(mean_rev)) / F.lit(std_rev), 2)
).withColumn(
    "is_anomaly_15", F.when(F.abs(F.col("z_score")) > 1.5, 1).otherwise(0)
)

count_2   = anomalies.filter(F.col("is_anomaly") == 1).count()
count_15  = anomalies_15.filter(F.col("is_anomaly_15") == 1).count()
print(f"Anomalies at 2.0σ: {count_2}")
print(f"Anomalies at 1.5σ: {count_15}")
print(f"Extra anomalies flagged by loosening threshold: {count_15 - count_2}")

print("\n-- Transactions flagged at 1.5σ but NOT at 2σ --")
(anomalies_15.filter((F.col("is_anomaly_15") == 1) & (F.abs(F.col("z_score")) <= 2))
             .select("transaction_id", "customer", "region",
                     "category", "revenue", "z_score")
             .show())

banner("BONUS 7 — region_health_score (composite)")

region_metrics = (
    df.groupBy("region")
      .agg(
          F.sum("revenue").alias("total_revenue"),
          F.avg("revenue").alias("avg_order_value"),
          F.count("*").alias("txn_count"),
      )
)

# Min-max normalize each metric to 0–1, then weight and sum
agg = region_metrics.agg(
    F.min("total_revenue").alias("min_rev"),   F.max("total_revenue").alias("max_rev"),
    F.min("avg_order_value").alias("min_aov"), F.max("avg_order_value").alias("max_aov"),
    F.min("txn_count").alias("min_cnt"),       F.max("txn_count").alias("max_cnt"),
).collect()[0]

def norm(col, mn, mx):
    # guard against divide-by-zero if all values are equal
    return F.when(F.lit(mx == mn), F.lit(0.0)) \
            .otherwise((F.col(col) - F.lit(mn)) / F.lit(mx - mn))

region_health = (
    region_metrics
    .withColumn("n_rev", norm("total_revenue",   agg["min_rev"], agg["max_rev"]))
    .withColumn("n_aov", norm("avg_order_value", agg["min_aov"], agg["max_aov"]))
    .withColumn("n_cnt", norm("txn_count",       agg["min_cnt"], agg["max_cnt"]))
    .withColumn(
        "region_health_score",
        F.round(
            F.col("n_rev") * 0.5
          + F.col("n_aov") * 0.3
          + F.col("n_cnt") * 0.2,
          3,
        ),
    )
    .select(
        "region",
        F.round("total_revenue", 2).alias("total_revenue"),
        F.round("avg_order_value", 2).alias("avg_order_value"),
        "txn_count",
        "region_health_score",
    )
    .orderBy(F.desc("region_health_score"))
)

print("Weights: revenue 50% | AOV 30% | txn count 20%")
region_health.show()

# ------------------------------------------------------------
banner("LAB COMPLETE ✅")
print("All 7 parts + 7 bonus exercises executed successfully.")
print("Outputs written to ./output/ as partitioned Parquet files.")

spark.stop()