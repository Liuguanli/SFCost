import numpy as np
import pandas as pd
import argparse
import os
import sys

from query_generator_osm import generate_range_queries_osm

root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(root_dir)
from constants import *

np.random.seed(SEED)

from constants import RANGE_QUERY_FILENAME_TEMPLATE, QUERY_PATH

def generate_range_queries_synthetic(n_queries, dimensions, distribution, query_range, bounds, skewness=None):
    queries = []
    query_range = [query_range[d] * (bounds[d][1] - bounds[d][0]) for d in range(dimensions)]

    if distribution == 'uniform':
        adjusted_bounds = [(b[0] + r/2, b[1] - r/2) for b, r in zip(bounds, query_range)]
        centers = np.random.uniform(low=[b[0] for b in adjusted_bounds], high=[b[1] for b in adjusted_bounds], size=(n_queries, dimensions))
    elif distribution == 'normal':
        centers = np.zeros((n_queries, dimensions))
        for d in range(dimensions):
            mean = (bounds[d][1] + bounds[d][0]) / 2
            std = (bounds[d][1] - bounds[d][0]) / 6
            # centers[:, d] = np.random.normal(loc=mean, scale=std, size=n_queries)
            centers[:, d] = np.clip(np.random.normal(loc=mean, scale=std, size=n_queries), bounds[d][0] + query_range[d]/2, bounds[d][1] - query_range[d]/2)
    elif distribution == 'skewed' and skewness is not None:
        centers = np.zeros((n_queries, dimensions))
        for d in range(dimensions):
            mean = (bounds[d][1] + bounds[d][0]) / 2
            std = (bounds[d][1] - bounds[d][0]) / 6
            skewed_data = np.random.normal(loc=mean, scale=std, size=n_queries) ** skewness
            centers[:, d] = np.clip(skewed_data, bounds[d][0] + query_range[d]/2, bounds[d][1] - query_range[d]/2)
    else:
        raise ValueError("Unsupported distribution type")

    # Generate query bounds
    for center in centers:
        min_bounds = []
        max_bounds = []
        for c, r, b in zip(center, query_range, bounds):
            min_bound = max(c - r/2, b[0])
            min_bound = min(min_bound, b[1] - r)
            max_bound = min(c + r/2, b[1])
            max_bound = max(max_bound, min_bound + r)
            min_bounds.append(min_bound)
            max_bounds.append(max_bound)
        query_bounds = min_bounds + max_bounds
        queries.append(query_bounds)

    return queries

def save_queries_to_csv(queries, file_path, query_type="range"):
    # 6 decimal places
    queries = np.round(queries, 6)
    
    # Determine number of dimensions
    dimensions = queries.shape[1]
    if query_type == "range":
        # Generate column names based on dimensions
        dimensions = dimensions // 2
        column_names = [f"{dim}{i}" for i in range(1, 3) for dim in 'xyz'[:dimensions]]
        df = pd.DataFrame(queries, columns=column_names)
    else:
        # For knn, point, insertion, the column names are simply the first 'dimensions' letters of 'xyz'
        column_names_base = 'xyz'
        column_names = [column_names_base[i % len(column_names_base)] + str(i // len(column_names_base) + 1) for i in range(dimensions)]
        df = pd.DataFrame(queries, columns=column_names)
   
    df.to_csv(file_path, index=False, header=False)
    # print(f"Queries saved to {file_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate queries for synthetic data.")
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

        data_distribution = args.output.split("_")[0]       # data_distributuion

        if data_distribution in ['us']:
            queries = generate_range_queries_osm(
                n_queries=args.n_queries,
                dimensions=args.dimensions,
                distribution=args.distribution,
                query_range=args.query_range,
                bounds=args.bounds,
                skewness=args.skewness,
                data_file_name=args.data_file_name
            )
        else:
            queries = generate_range_queries_synthetic(
                n_queries=args.n_queries, 
                dimensions=args.dimensions, 
                distribution=args.distribution, 
                query_range=args.query_range, 
                bounds=args.bounds, 
                skewness=args.skewness
            )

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
        save_queries_to_csv(queries, os.path.join(dir_path, args.output), args.query_type)

if __name__ == "__main__":
    main()


## range
# python tools/query_generator.py --query_type range --n_queries 20 --dimensions 2 --distribution normal --bounds 0 1 --bounds 0 1 --query_range 0.1 0.1 --output range_1000_2_uniform_1_0.001x0.001.csv
# python tools/synthetic_query_generator.py --query_type range --n_queries 20 --dimensions 2 --distribution skewed --skewness 4 --bounds 0 1 --bounds 0 1 --query_range 0.1 0.1
# python tools/synthetic_query_generator.py --query_type range --n_queries 20 --dimensions 2 --distribution uniform --bounds 0 1 --bounds 0 1 --query_range 0.1 0.1

## knn
# python tools/synthetic_query_generator.py --query_type knn --n_queries 100 --dimensions 2 --distribution normal --bounds 0 1 --bounds 0 1
# python tools/synthetic_query_generator.py --query_type knn --n_queries 100 --dimensions 2 --distribution skewed --skewness 2 --bounds 0 1 --bounds 0 1
# python tools/synthetic_query_generator.py --query_type knn --n_queries 100 --dimensions 2 --distribution uniform --bounds 0 1 --bounds 0 1


## insert_point
# python tools/synthetic_query_generator.py --query_type insert_point --n_queries 1000 --dimensions 2 --distribution normal --bounds 0 1 --bounds 0 1 --query_range 0.01 0.01 --frequency 18 2 --data_file_name data_10000_2_uniform_1.csv

## insert
# python tools/synthetic_query_generator.py --query_type insert --n_queries 1000 --dimensions 2 --distribution uniform --skewness 1 --bounds 0 1 --bounds 0 1
# python tools/synthetic_query_generator.py --query_type insert --n_queries 1000 --dimensions 2 --distribution normal --skewness 1 --bounds 0 1 --bounds 0 1
# python tools/synthetic_query_generator.py --query_type insert --n_queries 1000 --dimensions 2 --distribution normal --skewness 1 --bounds 0 1 --bounds 0 1
# python tools/synthetic_query_generator.py --query_type insert --n_queries 1000 --dimensions 2 --distribution skewed --skewness 4 --bounds 0 1 --bounds 0 1