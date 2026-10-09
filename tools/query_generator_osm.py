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

# TODO 1 read osm dataset
# TODO 2 generate query windows
# TODO use latitude and longitude

def generate_range_queries_osm(**kwargs):
    
    n_queries = kwargs.get("n_queries", 100)
    dimensions = kwargs.get("dimensions", 2)
    distribution = kwargs.get("distribution", "uniform")
    query_range = kwargs.get("query_range", [0.01, 0.01])
    bounds = kwargs.get("bounds", [[0, 1], [0, 1]])
    skewness = kwargs.get("skewness", 1)
    data_file_name = kwargs.get("data_file_name", 0.5)

    df = pd.read_csv(data_file_name, header=None)
    # Initialize an empty list to store the generated queries.
    queries = []
    bounds = [(df[col].min(), df[col].max()) for col in df.columns]

    query_range = [query_range[d] * (bounds[d][1] - bounds[d][0]) for d in range(dimensions)]
    
    # Generate query centers based on the specified distribution.
    if distribution == 'uniform':
        # Randomly sample n_queries points from the dataframe to serve as query centers.
        sample_indices = np.random.choice(df.index, size=n_queries, replace=False)
        centers = df.iloc[sample_indices].values
    elif distribution == 'normal':
        # Calculate the mean and standard deviation for each dimension in the dataframe.
        centers = np.zeros((n_queries, dimensions))
        for d in range(dimensions):
            mean = (bounds[d][1] + bounds[d][0]) / 2
            std = (bounds[d][1] - bounds[d][0]) / 6
            lower_bound = np.full((n_queries,), bounds[d][0] + query_range[d]/2)
            upper_bound = np.full((n_queries,), bounds[d][1] - query_range[d]/2)
            centers[:, d] = np.clip(np.random.normal(loc=mean, scale=std, size=n_queries), lower_bound, upper_bound)
    elif distribution == 'skewed' and skewness is not None:
        # Apply skewness transformation to the dataframe.
        # skewed_data = df ** skewness
        centers = np.zeros((n_queries, dimensions))
        for d in range(dimensions):
            mean = (bounds[d][1] + bounds[d][0]) / 2
            std = (bounds[d][1] - bounds[d][0]) / 6
            skewed_data = np.random.normal(loc=mean, scale=std, size=n_queries) ** skewness
            lower_bound = np.full((n_queries,), bounds[d][0] + query_range[d]/2)
            upper_bound = np.full((n_queries,), bounds[d][1] - query_range[d]/2)
            centers[:, d] = np.clip(skewed_data, lower_bound, upper_bound)
        # # Randomly sample n_queries points from the skewed dataframe to serve as query centers.
        # sample_indices = np.random.choice(skewed_data.index, size=n_queries, replace=False)
        # centers = skewed_data.iloc[sample_indices].values
    else:
        # Raise an error if the distribution type is unsupported.
        raise ValueError("Unsupported distribution type")

    # Generate query bounds for each center.
    for center in centers:
        min_bounds = []
        max_bounds = []
        for c, r, b in zip(center, query_range, bounds):
            # Calculate the minimum and maximum bounds for each dimension.
            min_bound = max(c - r/2, b[0])
            min_bound = min(min_bound, b[1] - r)
            max_bound = min(c + r/2, b[1])
            max_bound = max(max_bound, min_bound + r)
            min_bounds.append(min_bound)
            max_bounds.append(max_bound)
        # Combine the minimum and maximum bounds to form the query bounds.
        query_bounds = min_bounds + max_bounds
        # Append the query bounds to the list of queries.
        queries.append(query_bounds)
   
    return queries

def save_queries_to_sql(args, queries):
    # 6 decimal places
    queries = np.round(queries, 6)
    
    # Determine number of dimensions
    dimensions = queries.shape[1]
    table_column_names = ["latitude", "longitude"]
    if args.query_type == "range":
        # Generate column names based on dimensions
        dimensions = dimensions // 2
        column_names = [f"{dim}{i}" for i in range(1, 3) for dim in 'xyz'[:dimensions]]
        column_names = [f"q{i}_low" for i in range(1, dimensions + 1)] + \
                       [f"q{i}_high" for i in range(1, dimensions + 1)]
        
        df = pd.DataFrame(queries, columns=column_names)

        # 存储生成的 SQL 查询语句
        sql_queries = []
        
        # 遍历每一行，生成对应的 SQL 查询语句
        for index, row in df.iterrows():
            if args.query_type == "range":
                conditions = []
                for i in range(1, dimensions + 1):
                    low = row[f"q{i}_low"]
                    high = row[f"q{i}_high"]
                    conditions.append(f"{table_column_names[i - 1]} BETWEEN {low} AND {high}")
                where_clause = " AND ".join(conditions)
                sql_query = f"SELECT * FROM osm WHERE {where_clause};"

            sql_queries.append(sql_query)

        sql_file_path = f"data/query/{args.output}"

        with open(sql_file_path, 'w') as file:
            for query in sql_queries:
                file.write(query + '\n')
        
        print(f"SQL queries saved to {sql_file_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate queries for OSM data.")
    parser.add_argument("--query_type", type=str, choices=['range', 'knn', 'point', 'insert', 'insert_point'], required=True, help="Type of query to generate (range or knn).")
    parser.add_argument("--n_queries", type=int, required=True, help="Number of queries to generate.")
    parser.add_argument("--dimensions", type=int, required=True, help="Number of dimensions for the data points.")
    parser.add_argument("--distribution", type=str, required=True, help="Distribution of the query centers (uniform, normal, skewed, and some real datasets).")
    parser.add_argument("--output", type=str, help="The output file path of the generated query.")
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

        queries = generate_range_queries_osm(
            n_queries=args.n_queries,
            dimensions=args.dimensions,
            distribution=args.distribution,
            query_range=args.query_range,
            bounds=args.bounds,
            skewness=args.skewness,
            data_file_name=args.data_file_name
        )

        # queries = generate_range_queries_osm(args)

        # range_str = "x".join([str(_) for _ in args.query_range])
        # file_name = RANGE_QUERY_FILENAME_TEMPLATE.format(
        #     query_type=args.query_type,
        #     n_queries=args.n_queries,
        #     dimensions=args.dimensions,
        #     distribution=args.distribution,
        #     skewness=args.skewness,
        #     range_str=range_str
        # )

    dir_path = QUERY_PATH
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)
    if queries:
        save_queries_to_sql(args, queries)

if __name__ == "__main__":
    main()


## range
# python tools/query_generator_osm.py --data_file_name /media/liuguanli/T7/Ubuntu_Datasets/us_100000000.csv --query_type range --n_queries 20 --dimensions 2 --distribution normal --bounds 0 1 --bounds 0 1 --query_range 0.1 0.1
