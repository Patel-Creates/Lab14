# Big Data Analytics Lab
## Optimize Business Processes Using Big Data Analytics

**Course:** Cloud Industry Trends
**Lab:** 14
**Author:** Dharti
**Date:** April 19, 2026

---

## Overview
This lab demonstrates big data analytics using PySpark on a simulated retail transactions dataset (20 records across 4 regions, 3 categories, 9 customers).

---

## How to Run

### Prerequisites
- Python 3.9
- PySpark 4.x (`pip install pyspark`)
- Java 17 (`brew install openjdk@17`)

### Environment Setup
```bash
export JAVA_HOME=/opt/homebrew/opt/openjdk@17
export JAVA_TOOL_OPTIONS="--add-opens=java.base/javax.security.auth=ALL-UNNAMED"
```

### Execute
```bash
python3 big_data_analytics_lab.py
```

---

## Lab Parts Completed

| Part | Topic | Type |
|------|-------|------|
| 1 | Summary stats, revenue by category/region | Descriptive |
| 2 | Drill-down, pivot, monthly trends | Diagnostic |
| 3 | Rankings, running totals, window functions | Advanced |
| 4 | RFM scoring, ML feature engineering | Predictive |
| 5 | Customer segmentation (Champions → At Risk) | Use Case |
| 6 | Anomaly detection using z-scores | Use Case |
| 7 | Parquet output for downstream use | Data Engineering |

All 7 bonus exercises also completed.


## Output Files
Parquet files written to `./output/`:
- `transactions_parquet/` — partitioned by region
- `customer_segments_parquet/` — RFM segment labels
- `anomalies_parquet/` — flagged anomalous transactions
