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
    df = pd.read_parquet(args.data_file_name)
    for col in date_columns:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors='coerce')
    date_cols = df.select_dtypes(include=['datetime']).columns
    date_stats = df[date_cols].agg(['min', 'max'])

    min_commit, max_commit = date_stats.loc['min', 'l_commitdate'], date_stats.loc['max', 'l_commitdate']
    min_ship, max_ship = date_stats.loc['min', 'l_shipdate'], date_stats.loc['max', 'l_shipdate']
    min_receipt, max_receipt = date_stats.loc['min', 'l_receiptdate'], date_stats.loc['max', 'l_receiptdate']

    query_range = args.query_range
    commit_range = int(query_range[0] * (max_commit - min_commit).days)
    ship_range = int(query_range[0] * (max_ship - min_ship).days)
    receipt_range = int(query_range[0] * (max_receipt - min_receipt).days)

    commit_dates = pd.date_range(start=min_commit, end=max_commit - pd.Timedelta(days=commit_range), periods=args.n_queries).round('S').to_pydatetime()
    ship_dates = pd.date_range(start=min_ship, end=max_ship - pd.Timedelta(days=ship_range), periods=args.n_queries).round('S').to_pydatetime()
    receipt_dates = pd.date_range(start=min_receipt, end=max_receipt - pd.Timedelta(days=receipt_range), periods=args.n_queries).round('S').to_pydatetime()

    queries = []
    for i in range(args.n_queries):
        start_commit, end_commit = commit_dates[i], commit_dates[i] + pd.Timedelta(days=commit_range)
        start_ship, end_ship = max(start_commit, ship_dates[i]), max(start_commit + pd.Timedelta(days=1), ship_dates[i] + pd.Timedelta(days=ship_range))
        start_receipt, end_receipt = max(start_ship, receipt_dates[i]), max(start_ship + pd.Timedelta(days=1), receipt_dates[i] + pd.Timedelta(days=receipt_range))

        query = f"""
        SELECT * FROM tpch_lineitem
        WHERE l_commitdate BETWEEN '{start_commit}' AND '{end_commit}'
        AND l_shipdate BETWEEN '{start_ship}' AND '{end_ship}'
        AND l_receiptdate BETWEEN '{start_receipt}' AND '{end_receipt}';
        """
        queries.append(query)

    sql_file_path = f"data/query/{args.output}"
    with open(sql_file_path, "w", encoding="utf-8") as file:
        for query in queries:
            file.write(query + "\n\n")

    print(f"SQL queries saved to {sql_file_path}")



def main():
    parser = argparse.ArgumentParser(description="Generate queries for TPCH data.")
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


# python tools/query_generator_tpch.py --data_file_name /media/liuguanli/T7/Ubuntu_Datasets/tpch/tpc_16.parquet --query_type range --n_queries 20 --dimensions 2 --distribution normal --bounds 0 1 --bounds 0 1 --query_range 0.1 0.1
