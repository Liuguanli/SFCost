
import os
from dotenv import load_dotenv
from datetime import datetime, date

# load .env
load_dotenv()

DATASET_COLUMNS = {
    "amazon": ["record_timestamp", "user_id"],
    "nyc": ["Start_Lon", "Start_Lat"],
    "osm": ["latitude", "longitude"],
    "tpch": ["l_commitdate", "l_shipdate", "l_receiptdate"],
}

DATA_TYPES = {
    "record_timestamp": date,
    "user_id": str,
    "Start_Lon": float,
    "Start_Lat": float,
    "latitude": float,
    "longitude": float,
    "l_commitdate": datetime,
    "l_shipdate": datetime,
    "l_receiptdate": datetime,
}

SEED = 42

LOG_DIR = './log'

DATASET_FILENAME_TEMPLATE = "{distribution}_{size}_{dimensions}_{skewness}.csv"

DATASET_PATH = "data/datasets"

WORKLOAD_PATH = "data/workloads"

QUERY_PATH = "data/query"

ADAPTED_PATH = "data/adapted"

SFC_OUTPUT_PATH = "data/sfc_output"

SFC_OUTPUT_FILE = "{type}_{bit_num}_{dim}_{data_file_prefix}_{is_rank_space}"

SFC_OUTPUT_PATH = "data/sfc_output"

HDD_PATH = os.getenv('HDD_PATH')
SSD_PATH = os.getenv('SSD_PATH')
IS_HDD = os.getenv('IS_HDD')
INDEX_PATH = HDD_PATH if IS_HDD or IS_HDD == "True" else SSD_PATH
DISK_TYPE = "HDD" if IS_HDD else "SSD"

BLOCK_SIZE_SUFFIX = 4
BLOCK_SIZE = 1024 * BLOCK_SIZE_SUFFIX
BUFFER = 0

RANGE_QUERY_FILENAME_TEMPLATE = "{query_type}_{n_queries}_{dimensions}_{distribution}_{skewness}_{range_str}"

QUERY_ESTIMATION_OUTPUT_PATH = "result/exp1_" + DISK_TYPE + "/" + str(BLOCK_SIZE_SUFFIX) + "K" + "/{type}/cost/{bit_num}_{page_size}_{dim}_{parameter_m}_{data_file_prefix}_{range_query_prefix}_{is_rank_space}.txt"
RANGE_QUERY_OUTPUT_PATH = "result/exp1_" + DISK_TYPE + "/" + str(BLOCK_SIZE_SUFFIX) + "K" + "/{type}/range/{bit_num}_{page_size}_{dim}_{data_file_prefix}_{range_query_prefix}_{is_rank_space}.txt"
BUILD_OUTPUT_PATH = "result/exp1_" + DISK_TYPE + "/" + str(BLOCK_SIZE_SUFFIX) + "K" + "/{type}/build/{bit_num}_{page_size}_{dim}_{data_file_prefix}_{is_rank_space}.txt"


QUERY_ESTIMATION_HUDI_OUTPUT_PATH = "result/exp2_" + DISK_TYPE + "/" + str(BLOCK_SIZE_SUFFIX) + "K" + "/{type}/cost/{bit_num}_{page_size}_{dim}_{parameter_m}_{data_file_prefix}_{range_query_prefix}_{is_rank_space}.txt"
HUDI_QUERY_RESULT_OUTPUT_PATH = "result/exp2_" + DISK_TYPE + "/" + str(BLOCK_SIZE_SUFFIX) + "K" + "/{type}/range/{bit_num}_{page_size}_{dim}_{data_file_prefix}_{range_query_prefix}_{is_rank_space}.txt"
