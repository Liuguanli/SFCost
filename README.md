### Datasets

| **Datasets**                | **Details** | **Size** | **Source** |
|-----------------------------|------------|---------|------------|
| Synthetic datasets (numeric data) |  |  |  |
| OSM                         |  |  |  |
| NYC                         |  |  |  |
| TPCH                        |  |  |  |
| Amazon Review               |  |  |  |

### Query Workloads

| **Query Workloads**         | **Details** | **Query Type** | **Performance Metric** |
|-----------------------------|------------|---------------|------------------------|
| OSM and Synthetic           |  |  |  |
| NYC                         |  |  |  |
| TPCH                        |  |  |  |
| Amazon Review               |  |  |  |


#### Amazon Review Query workloads Specification

| **Analysis Goal**          | **Recommended Queries** | **Purpose** |
|---------------------------|----------------------|------------|
| **Active User Analysis**   | Query 1             | Number of reviews submitted in the last `n` months |
|                            | Query 2             | Monthly review trends per user |
| **Fake/Spam Review Detection** | Query 3         | Count of 1-star & 5-star reviews in the past year |
|                            | Query 4             | Percentage of `verified_purchase` reviews |
| **Purchase Interest Shift** | Query 5             | Number of reviews per `product_category` in the last `n` months |
|                            | Query 6             | Change in `product_category` purchases over the past year |
| **Review Quality Analysis** | Query 7            | Count of `one-word reviews` in the last `n` months |
|                            | Query 8            | Average review length per user in the last `n` months |
| **Influential User Identification** | Query 9     | Users with the highest number of `helpful_votes` |
|                            | Query 10             | Users who reviewed the most `product_id` |
