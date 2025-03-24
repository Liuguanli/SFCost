import re
import sqlparse
from typing import List, Dict, Tuple, Union
from sqlparse.sql import Where, Comparison
from sqlparse.tokens import Keyword, DML
from sqlparse.tokens import Whitespace, Newline
import argparse
import os
import sys
from typing import Dict, List, Tuple, Union

root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '.'))
sys.path.append(root_dir)
from row_util import convert_value

root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(root_dir)
from constants import *



def extract_conditions(query: str, target_columns: List[str]) -> Dict[str, Tuple[str, Union[str, Tuple[str, str]]]]:
    """
    Extracts conditions from the SQL `WHERE` clause, supporting `BETWEEN`, `=`, `>`, `<`, `>=`, `<=` operators.

    :param query: SQL query string
    :param target_columns: List of columns to extract conditions for
    :return: Dictionary {column_name: (operator, value)}
    """
    parsed = sqlparse.parse(query)[0]
    where_clause = None

    # ✅ Locate the WHERE clause
    for token in parsed.tokens:
        if isinstance(token, Where):
            where_clause = token
            break

    if not where_clause:
        return {}

    conditions = {}
    # Remove `Whitespace` and `Newline` tokens
    tokens = [t for t in where_clause.tokens if not t.ttype in (Whitespace, Newline)]
    i = 0

    while i < len(tokens):
        token = tokens[i]

        # ✅ Handle `column BETWEEN x AND y`
        if token.ttype is Keyword and token.value.upper() == "BETWEEN":
            column_name = tokens[i - 1].value  # Column before `BETWEEN`

            if column_name in target_columns:
                lower_bound = convert_value(tokens[i + 1].value.strip("'\""), DATA_TYPES[column_name])
                upper_bound = convert_value(tokens[i + 3].value.strip("'\""), DATA_TYPES[column_name])

                conditions[column_name] = ("BETWEEN", (lower_bound, upper_bound))
                i += 3  # Skip after `AND`

        # ✅ Handle `column = value` or `column >= value`
        elif isinstance(token, Comparison):
            tokens_list = [t.value.strip() for t in token.tokens if t.value.strip()]
            if len(tokens_list) >= 3:
                field, op, value = tokens_list[0], tokens_list[1], tokens_list[2]
                value = convert_value(value.strip("'\""), DATA_TYPES[column_name])
                if field in target_columns:
                    conditions[field] = (op, value)

        i += 1

    return conditions


def load_sql_queries(file_path: str) -> List[str]:
    """
    Reads SQL queries from a file, removes comments, and splits them into multiple statements.

    :param file_path: Path to the SQL query file
    :return: List of SQL queries
    """
    with open(file_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    
    # ✅ Remove lines that start with `--` or `#` (comments)
    sql_lines = [line for line in lines if not re.match(r"^\s*(--|#)", line)]
    
    # ✅ Join lines to reconstruct full SQL queries
    sql_content = " ".join(sql_lines)

    # ✅ Remove extra whitespace and ensure `;` is used as a delimiter
    cleaned_sql = re.sub(r"\s+", " ", sql_content.strip())

    # ✅ Split queries by `;`
    queries = [q.strip() for q in cleaned_sql.split(";") if q.strip()]
    return queries


def analyze_sql_queries(file_path: str, target_columns: list) -> Dict[int, Dict[str, Tuple[str, Union[str, Tuple[str, str]]]]]:
    """
    Parses each SQL query in the file and extracts boundary conditions from the `WHERE` clause.

    :param file_path: Path to the SQL query file
    :return: Dictionary {query_index: {column_name: (operator, value)}}
    """
    queries = load_sql_queries(file_path)
    results = {}

    for idx, query in enumerate(queries):
        # print(f"🔍 **Parsing Query {idx + 1}**:\n{query}\n")
        
        conditions = extract_conditions(query, target_columns)

        if conditions:
            results[idx] = conditions
            # results_list.append(res)

        #     # ✅ Print extracted conditions
        #     for field, (op, value) in conditions.items():
        #         if op == "BETWEEN":
        #             print(f"📌 **Column**: {field}, **Operator**: {op}, **Lower Bound**: {value[0]}, **Upper Bound**: {value[1]}")
        #         else:
        #             print(f"📌 **Column**: {field}, **Operator**: {op}, **Value**: {value}")
        
        # print("\n" + "-" * 50 + "\n")
        # break

    return results


if __name__ == "__main__":
    # ✅ Define dataset-column mappings
    dataset_columns = {
        "amazon": ["record_timestamp", "user_id"],
        "nyc": ["Start_Lon", "Start_Lat"],
        "osm": ["latitude", "longitude"],
        "tpch": ["l_commitdate", "l_shipdate", "l_receiptdate"],
    }

    # ✅ Argument parsing with --sql_file and --dataset
    parser = argparse.ArgumentParser(description="Analyze SQL queries and extract WHERE clause conditions.")
    parser.add_argument("--sql_file", type=str, required=True, help="Path to the SQL query file")
    parser.add_argument("--dataset", type=str, choices=dataset_columns.keys(), required=True, help="Specify the dataset (amazon, nyc, osm, tpch) to use predefined columns")

    args = parser.parse_args()

    sql_file = args.sql_file
    dataset_name = args.dataset

    # ✅ Validate SQL file existence
    if not os.path.exists(sql_file):
        print(f"❌ Error: SQL file '{sql_file}' not found!")
        exit(1)

    # ✅ Retrieve the correct columns for the dataset
    target_columns = dataset_columns[dataset_name]

    print(f"📂 Processing SQL File: {sql_file}")
    print(f"🛠 Using Columns: {target_columns}")

    # ✅ Analyze queries
    where_conditions = analyze_sql_queries(sql_file, target_columns)

    print("\n🎯 **Final Extracted Conditions:**", where_conditions)


# # Amazon Reviews dataset
# python tools/sql_to_query.py --sql_file ./data/query/amazon_range_1000_2_uniform_1_0.001x0.001.sql --dataset amazon

# # NYC dataset
# python tools/sql_to_query.py --sql_file ./data/query/nyc_range_1000_2_uniform_1_0.001x0.001.sql --dataset nyc

# # OSM dataset
# python tools/sql_to_query.py --sql_file ./data/query/osm_range_1000_2_uniform_1_0.001x0.001.sql --dataset osm

# # TPCH dataset
# python tools/sql_to_query.py --sql_file ./data/query/tpch_range_1000_2_uniform_1_0.001x0.001.sql --dataset tpch

# # 🛠 **Example Usage**
# if __name__ == "__main__":

#     datasets = {
#         "amazon": {
#             "sql_file": "./data/query/amazon_range_1000_2_uniform_1_0.001x0.001.sql",
#             "target_columns": ["record_timestamp", "user_id"],
#         },
#         "nyc": {
#             "sql_file": "./data/query/nyc_range_1000_2_uniform_1_0.001x0.001.sql",
#             "target_columns": ["Start_Lon", "Start_Lat"],
#         },
#         "osm": {
#             "sql_file": "./data/query/osm_range_1000_2_uniform_1_0.001x0.001.sql",
#             "target_columns": ["latitude", "longitude"],
#         },
#         "tpch": {
#             "sql_file": "./data/query/tpch_range_1000_2_uniform_1_0.001x0.001.sql",
#             "target_columns": ["l_commitdate", "l_shipdate", "l_receiptdate"],
#         },
#     }

#     sql_file = "./data/query/amazon_range_1000_2_uniform_1_0.001x0.001.sql"
#     target_columns = ["record_timestamp", "user_id"]

#     sql_file = "./data/query/nyc_range_1000_2_uniform_1_0.001x0.001.sql"
#     target_columns = ["Start_Lon", "Start_Lat"]

#     sql_file = "./data/query/osm_range_1000_2_uniform_1_0.001x0.001.sql"
#     target_columns = ["latitude", "longitude"]
    
#     sql_file = "./data/query/tpch_range_1000_2_uniform_1_0.001x0.001.sql"
#     target_columns = ["l_commitdate", "l_shipdate", "l_receiptdate"]


#     where_conditions = analyze_sql_queries(sql_file, target_columns)
    
#     # print("\n📊 **Final Parsed Results**:", where_conditions)
