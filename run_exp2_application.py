import json
import logging
import os
import sys
import shutil
import subprocess
import time
from constants import *
from tools.cost_function import *

import subprocess
from tools.sql_to_query import analyze_sql_queries
from tools.row_util import map_column_value_to_unsigned


def execute_command(command):

    global logger

    logger.info(f"execute_command: {command}")

    start_time_ns = time.perf_counter_ns()

    try:
        subprocess.run(command, check=True, shell=True)
    except subprocess.CalledProcessError as e:
        logger.error(f"Command failed: {e}")

    end_time_ns = time.perf_counter_ns()

    logger.info(f"finish execute_command")

    return end_time_ns - start_time_ns


def load_workload(data_file_name, workload):

    global logger

    logger.info(f"load_workload: {data_file_name} {workload}")

    range_queries = []
    with open(os.path.join(WORKLOAD_PATH, workload), "r") as json_file:
        workload = json.load(json_file)

        # Operation Section
        for query in workload['operations']:
            query_type = query['type']
            query_num = query['num']
            query_dimensions = query['dimensions']
            query_distribution = query['distribution']
            query_skewness = query.get('skewness', 1)
            # frequency = query.get('frequency', [1])
            query_bounds_params = ' '.join([f"--bounds {' '.join(map(str, bound))}" for bound in query['bounds']])
            
            if query_type == "range":

                query_ranges = query['query_range']

                for query_range in query_ranges:

                    query_range_params = ' '.join([str(val) for val in query_range])
                    range_str = "x".join([str(_) for _ in query_range])

                    file_name = RANGE_QUERY_FILENAME_TEMPLATE.format(
                        query_type=query_type,
                        n_queries=query_num,
                        dimensions=query_dimensions,
                        distribution=query_distribution,
                        skewness=query_skewness,
                        range_str=range_str
                    )

                    if "amazon" in data_file_name:
                        file_name = "amazon_" + file_name + ".sql"
                    elif "NYC" in data_file_name:
                        file_name = "nyc_" + file_name + ".sql"
                    elif "us" in data_file_name:
                        file_name = "osm_" + file_name + ".sql"
                    elif "tpch" in data_file_name:
                        file_name = "tpch_" + file_name + ".sql"
                    else:
                        file_name = file_name + ".csv"

                    range_queries.append(file_name)

                    logger.info(f"Query path: {os.path.join(QUERY_PATH, file_name)}")

                    if os.path.exists(os.path.join(QUERY_PATH, file_name)):
                        logger.info(f"File {file_name} already exists. Skipping command execution.")
                    else:
                        if "amazon" in data_file_name:
                            query_command = f"python tools/query_generator_amazon.py --data_file_name {data_file_name} --output {file_name} --query_type {query_type} --n_queries {query_num} --dimensions {query_dimensions} --distribution {query_distribution} --skewness {query_skewness} {query_bounds_params} --query_range {query_range_params}"
                        elif "NYC" in data_file_name:
                            query_command = f"python tools/query_generator_nyc.py --data_file_name {data_file_name} --output {file_name} --query_type {query_type} --n_queries {query_num} --dimensions {query_dimensions} --distribution {query_distribution} --skewness {query_skewness} {query_bounds_params} --query_range {query_range_params}"
                        elif "us" in data_file_name:
                            query_command = f"python tools/query_generator_osm.py --data_file_name {data_file_name} --output {file_name} --query_type {query_type} --n_queries {query_num} --dimensions {query_dimensions} --distribution {query_distribution} --skewness {query_skewness} {query_bounds_params} --query_range {query_range_params}"
                        elif "tpch" in data_file_name:
                            query_command = f"python tools/query_generator_tpch.py --data_file_name {data_file_name} --output {file_name} --query_type {query_type} --n_queries {query_num} --dimensions {query_dimensions} --distribution {query_distribution} --skewness {query_skewness} {query_bounds_params} --query_range {query_range_params}"
                        else:
                            query_command = f"python tools/query_generator.py --data_file_name {data_file_name} --output {file_name} --query_type {query_type} --n_queries {query_num} --dimensions {query_dimensions} --distribution {query_distribution} --skewness {query_skewness} {query_bounds_params} --query_range {query_range_params}"
                        execute_command(query_command)
                
                return range_queries
    
    logger.info(f"No range queries found in workload")
    return []


def load_dataset(dataset):

    global logger

    data_size = dataset.get('size', 0)

    # data_size is 0 means real datasets
    if data_size == 0:
        return None

    data_dimension = dataset.get('dimensions', '')
    data_distribution = dataset.get('distribution', '')
    data_skewness = dataset.get('skewness', '')
    data_bounds = dataset.get('bounds', [[]])
    data_bounds_params = ' '.join([f"--range {' '.join(map(str, bound))}" for bound in data_bounds])

    logger.info(f"data size: {data_size}")
    logger.info(f"data dimension: {data_dimension}")
    logger.info(f"data distribution: {data_distribution}")
    logger.info(f"data skewness: {data_skewness}")
    logger.info(f"data bounds: {data_bounds_params}")

    data_file_name = DATASET_FILENAME_TEMPLATE.format(
        size=data_size,
        dimensions=data_dimension,
        distribution=data_distribution,
        skewness=data_skewness
    )

    if os.path.exists(os.path.join(DATASET_PATH, data_file_name)):
        logger.info(f"File {data_file_name} already exists. Skipping command execution.")
    else:
        data_command = f"python tools/data_generator.py --size {data_size} --dimensions {data_dimension} --distribution {data_distribution} --skewness {data_skewness} {data_bounds_params}"
        logger.info(data_command)
        execute_command(data_command)

    return data_file_name


def run_exp2_application_sh(sfc_type, data_file_name, range_queries, baseline_config, dim, scala_file_name):
    global logger

    command = ['bash', 'run_hudi_script.sh', sfc_type, data_file_name, range_queries[0], str(dim), scala_file_name]
    logger.info(f"run_exp2_application_sh command: {command}")

    # print(command)
    result = subprocess.run(command, capture_output=True, text=True)

    logger.info(f"run_exp2_application_sh result: {result}")

    print('stdout:', result.stdout)
    print('stderr:', result.stderr)

def run_exp2_cost_function(sfc_type, data_file_name, range_queries, baseline_config, dim):
    global logger
    logger.info(f"run_exp2_cost_function: data_file_name:{data_file_name} baseline_config:{baseline_config}")
    data_file_prefix = os.path.splitext(os.path.basename(data_file_name))[0]

    for range_query_file_name in range_queries:

        selected_columns = [
            columns for key, columns in DATASET_COLUMNS.items() if key in range_query_file_name
        ][0]

        range_query_file_name_prefix = range_query_file_name.rstrip('.sql')
        range_query_file_name_absolute = os.path.join(QUERY_PATH, range_query_file_name)
        # print(range_query_file_name)
        # print(range_query_file_name_absolute)
        # print(selected_columns)

        query_maps = analyze_sql_queries(range_query_file_name_absolute, selected_columns)
        query_list = []


        bit_num = baseline_config.get("bit_num", 32)
        page_size = baseline_config.get("page_size", 100)
        is_rank_space = baseline_config.get("is_rank_space", False)
        parameter_m = baseline_config.get("parameter_m", 10)

        # print(query_maps)
        for idx, query in query_maps.items():
            lower = []
            upper = []
            for selected_column in selected_columns:
                (op, value) = query[selected_column]
                lower.append(map_column_value_to_unsigned(value[0], bit_num))
                upper.append(map_column_value_to_unsigned(value[1], bit_num))
            lower.extend(upper)

            query_list.append(lower)
            print(query)
            print(query_list)
            break



        query_estimation_output_path = QUERY_ESTIMATION_HUDI_OUTPUT_PATH.format(
            type=sfc_type,
            data_file_prefix=data_file_prefix,
            range_query_prefix=range_query_file_name_prefix,
            bit_num=bit_num,
            page_size=page_size,
            dim=dim,
            parameter_m=parameter_m,
            is_rank_space=is_rank_space
        )

        start_time_ns = time.perf_counter_ns()
        cost = sum([measure_sfc_hudi(sfc_type, query, bit_num, dim, is_rank_space, page_size, parameter_m) for query in query_list])
        elapsed_time_ns_range = time.perf_counter_ns() - start_time_ns
        logger.info(f"Cost: {cost}")

        os.makedirs(os.path.dirname(query_estimation_output_path), exist_ok=True)

        with open(query_estimation_output_path, "w") as f:
            if cost:
                f.write(f"Cost: {cost}\n")
            f.write(f"Elapsed time: {elapsed_time_ns_range}\n")


def process_experiment(experiment):

    range_queries = []

    global logger

    # if not experiment['available']:
    if not experiment.get('available', True):
        logger.info(f"experiment not available")
        return

    # Load/Generate Datasets
    data_file_name = load_dataset(experiment['dataset'])

    dim = experiment['dataset'].get('dimensions', 2)

    # used for both synthetic and real datasets
    data_file_name = experiment['dataset'].get('name', data_file_name)
    
    # Load/Generate Workloads
    for workload in experiment['workloads']:
        range_queries.extend(load_workload(data_file_name, workload))

    scala_file_name = experiment.get('script_path', "")

    logger.info(f"scala_file_name: {scala_file_name}")

    if not (scala_file_name and os.path.exists(scala_file_name)):
        return

    for baseline in experiment['baselines']:
        sfc_type = baseline['name']

        if not baseline.get('available', True):
            logger.info(f"{sfc_type} is not available")
            continue

        # config of a specific baseline
        baseline_config = baseline["config"]

        logger.info(f"-----------------Baseline name: {sfc_type}-----------------")
        logger.info(f"-----------------Baseline config: {baseline_config}-----------------")
        # print(sfc_type, data_file_name, range_queries, baseline_config, dim)
        # run_exp2_application_sh(sfc_type, data_file_name, range_queries, baseline_config, dim, scala_file_name)
        run_exp2_cost_function(sfc_type, data_file_name, range_queries, baseline_config, dim)

def main():

    global logger

    counter = 0
    configs = []
    for i, arg in enumerate(sys.argv[1:], start=1):
        configs.append(arg)
    print(configs)

    for config_file_path in configs:
        with open(config_file_path, "r") as json_file:
            config = json.load(json_file)

        logger = setup_logger(config_file_path)

        logger.info(f"-----------------Run config {config_file_path}-----------------")

        for experiment in config['experiments']:
            counter += 1
            logger.info(f"-----------------Processing experiment #{counter}-----------------")
            process_experiment(experiment)
            logger.info(f"-----------------Finish experiment #{counter}-----------------")

        logger.info(f"-----------------Finish config {config_file_path}-----------------")

def setup_logger(config_file_path):
    # Ensure the 'log' directory exists
    log_dir = LOG_DIR
    os.makedirs(log_dir, exist_ok=True)

    # Generate log filename based on config file path
    log_filename = f'{log_dir}/{config_file_path.rsplit(".", 1)[0].replace("/", "_")}.log'

    logger = logging.getLogger(config_file_path)
    logger.setLevel(logging.INFO)

    if logger.hasHandlers():
        logger.handlers.clear()

    file_handler = logging.FileHandler(log_filename, mode='w')
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)

    logger.addHandler(file_handler)

    return logger

if __name__ == "__main__":
    main()