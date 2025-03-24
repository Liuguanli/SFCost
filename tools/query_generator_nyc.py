import numpy as np
import pandas as pd
import argparse
import os
import sys

root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(root_dir)
from constants import *

np.random.seed(SEED)

from constants import RANGE_QUERY_FILENAME_TEMPLATE, QUERY_PATH


# get input file
# get query
# have query columns


# Available query columns:
# l_quantity [1,50] uniform distribution
# extendedprice [0, 50k] uniform, then decreasing to 100k
# discount [0.0, 0.1] uniform
# tax [0.0, 0.08]
# shipdate, commitdate, receiptdate are all uniformly distributed

date_columns = ['l_shipdate', 'l_commitdate', 'l_receiptdate']
def generate_range_queries(args):
    args.data_file_name
    df = pd.read_csv(args.data_file_name)

    # 定义纽约市的经纬度边界（大致范围）
    nyc_lat_min = 40.4774
    nyc_lat_max = 40.9176
    nyc_lon_min = -74.2591
    nyc_lon_max = -73.7004

    # 根据纽约市边界过滤数据（上下车位置均须在该范围内），不满足的直接抛弃
    df = df.loc[
        (df['Start_Lat'] >= nyc_lat_min) & (df['Start_Lat'] <= nyc_lat_max) &
        (df['Start_Lon'] >= nyc_lon_min) & (df['Start_Lon'] <= nyc_lon_max) &
        (df['End_Lat']   >= nyc_lat_min) & (df['End_Lat']   <= nyc_lat_max) &
        (df['End_Lon']   >= nyc_lon_min) & (df['End_Lon']   <= nyc_lon_max)
    ].copy()

    pickup_lons = df['Start_Lon'].dropna()
    pickup_lats = df['Start_Lat'].dropna()
    dropoff_lons = df['End_Lon'].dropna()
    dropoff_lats = df['End_Lat'].dropna()

    # 计算整体范围
    min_lon, max_lon = min(pickup_lons.min(), dropoff_lons.min()), max(pickup_lons.max(), dropoff_lons.max())
    min_lat, max_lat = min(pickup_lats.min(), dropoff_lats.min()), max(pickup_lats.max(), dropoff_lats.max())

    print(min_lon, min_lat, max_lon, max_lat)
    # 计算动态 offset（按 1% 的比例）
    lon_offset = (max_lon - min_lon) * args.query_range[0]
    lat_offset = (max_lat - min_lat) * args.query_range[1]

    pickup_samples = np.random.choice(pickup_lons.index, args.n_queries, replace=False)
    dropoff_samples = np.random.choice(dropoff_lons.index, args.n_queries, replace=False)

    sampled_pickup_points = list(zip(pickup_lons.loc[pickup_samples], pickup_lats.loc[pickup_samples]))
    sampled_dropoff_points = list(zip(dropoff_lons.loc[dropoff_samples], dropoff_lats.loc[dropoff_samples]))

    # 生成查询
    queries = []
    for i in range(args.n_queries):
        p_lon, p_lat = sampled_pickup_points[i]
        d_lon, d_lat = sampled_dropoff_points[i]

        # query = f"""
        # SELECT * FROM nyc_taxi_data
        # WHERE 
        #     (Start_Lon BETWEEN {p_lon - lon_offset} AND {p_lon + lon_offset} AND 
        #     Start_Lat BETWEEN {p_lat - lat_offset} AND {p_lat + lat_offset}) 
        # OR 
        #     (End_Lon BETWEEN {d_lon - lon_offset} AND {d_lon + lon_offset} AND 
        #     End_Lat BETWEEN {d_lat - lat_offset} AND {d_lat + lat_offset});
        # """
        query = f"""
        SELECT * FROM nyc_taxi_data
        WHERE Start_Lon BETWEEN {p_lon - lon_offset} AND {p_lon + lon_offset} AND 
            Start_Lat BETWEEN {p_lat - lat_offset} AND {p_lat + lat_offset};
        """
        queries.append(query)

    sql_file_path = f"data/query/{args.output}"
    with open(sql_file_path, "w", encoding="utf-8") as file:
        for query in queries:
            file.write(query + "\n\n")

    print(f"SQL queries saved to {sql_file_path}")

def main():
    parser = argparse.ArgumentParser(description="Generate queries for NYC data.")
    parser.add_argument("--query_type", type=str, choices=['range', 'knn', 'point', 'insert', 'insert_point'], required=True, help="Type of query to generate (range or knn).")
    parser.add_argument("--n_queries", type=int, required=True, help="Number of queries to generate.")
    parser.add_argument("--dimensions", type=int, required=True, help="Number of dimensions for the data points.")
    parser.add_argument("--distribution", type=str, required=True, help="Distribution of the query centers (uniform, normal, skewed, and some real datasets).")
    parser.add_argument("--output", type=str, required=True, help="The output file path of the generated query.")
    parser.add_argument("--bounds", type=float, nargs=2, action='append', required=False, help="Bounds for each dimension. Use twice for two dimensions.")
    
    # Only for range queries
    parser.add_argument("--query_range", type=float, nargs='+', help="Range for each dimension in range queries. Provide one value per dimension.")
    
    # Optional for skewed distribution
    parser.add_argument("--skewness", type=int, default=1, help="Skewness factor for skewed distribution. Default is 1.0.")

    # Optional for point query
    parser.add_argument("--data_file_name", type=str, help="For point query to sample data.")

    # Only for insert_point
    parser.add_argument("--frequency", type=int, nargs='+', help="Frequency of insertions and point queries.")

    args = parser.parse_args()

    if args.query_type == 'range':
        if not args.query_range:
            parser.error("--query_range is required for range queries.")
        generate_range_queries(args)


if __name__ == "__main__":
    main()


# python tools/query_generator_nyc.py --data_file_name data/datasets/yellow_tripdata_2009-01.csv --query_type range --n_queries 20 --dimensions 2 --distribution normal --bounds 0 1 --bounds 0 1 --query_range 0.1 0.1
