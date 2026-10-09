
# TODO
# 1. take json inputs
# 2. gen / prepare data
# 3. gen / prepare workloads
# 4. use spatialindex to build index for data_sfc pair and stored on disk

## Varying queries
# 5. use python code to measure the computational cost
# 6. use spatialindex to load index and execute query

import json
import logging
import os
import sys
import shutil
import subprocess
import time
from constants import *
from tools.cost_function import *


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


def execute_command_with_err(command):

    global logger
    logger.info(f"execute_command_with_err: {command}")

    start_time_ns = time.perf_counter_ns()

    try:
        retult = subprocess.run(command, shell=True, check=True, stderr=subprocess.PIPE, text=True)
    except subprocess.CalledProcessError as e:
        logger.error(f"Command failed: {e}")
        retult = None

    end_time_ns = time.perf_counter_ns()

    logger.info(f"finish execute_command_with_err")

    return retult, end_time_ns - start_time_ns


def load_dataset(dataset):

    global logger

    data_size = dataset.get('size', '')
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

def adapt_data(file_name):

    file_name_prefix = file_name.rstrip('.csv')
    file_name = os.path.join(SFC_OUTPUT_PATH, file_name)

    logger.info(f"File: {file_name}")

    os.makedirs(ADAPTED_PATH, exist_ok=True)
    os.makedirs(SFC_OUTPUT_PATH, exist_ok=True)
    output_file_absolute_path = os.path.join(ADAPTED_PATH, file_name_prefix)

    if os.path.exists(output_file_absolute_path):
        logger.info(f"File {file_name_prefix} already exists. Skipping command execution.")
    else:
        format_query_command = f"python tools/data_adaptor.py --type data --input {file_name} --output {output_file_absolute_path}"
        execute_command(format_query_command)

def adapt_query(file_name):

    file_name_prefix = file_name.rstrip('.csv')
    file_name = os.path.join(QUERY_PATH, file_name)

    logger.info(f"File: {file_name}")

    os.makedirs(ADAPTED_PATH, exist_ok=True)
    output_file_absolute_path = os.path.join(ADAPTED_PATH, file_name_prefix)

    if os.path.exists(output_file_absolute_path):
        logger.info(f"File {file_name_prefix} already exists. Skipping command execution.")
    else:
        format_query_command = f"python tools/data_adaptor.py --type range_query --input {file_name} --output {output_file_absolute_path}"
        execute_command(format_query_command)

def load_workload(workload, absolute_data_file_name):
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
            frequency = query.get('frequency', [1])
            query_bounds_params = ' '.join([f"--bounds {' '.join(map(str, bound))}" for bound in query['bounds']])

            filename = os.path.basename(absolute_data_file_name)
            first_part = filename.split("_")[0]       # data_distributuion

            if query_type == "range":

                query_ranges = query['query_range']

                for query_range in query_ranges:

                    query_range_params = ' '.join([str(val) for val in query_range])
                    range_str = "x".join([str(_) for _ in query_range])

                    file_name = RANGE_QUERY_FILENAME_TEMPLATE.format(
                        data_distribution=first_part,
                        query_type=query_type,
                        n_queries=query_num,
                        dimensions=query_dimensions,
                        distribution=query_distribution,
                        skewness=query_skewness,
                        range_str=range_str
                    )

                    range_queries.append(file_name)
                                    
                    if os.path.exists(os.path.join(WORKLOAD_PATH, file_name)):
                        logger.info(f"File {file_name} already exists. Skipping command execution.")
                    else:
                        query_command = f"python tools/query_generator.py --output {file_name} --data_file_name {absolute_data_file_name} --query_type {query_type} --n_queries {query_num} --dimensions {query_dimensions} --distribution {query_distribution} --skewness {query_skewness} {query_bounds_params} --query_range {query_range_params}"
                        execute_command(query_command)
                
        return range_queries
    
    logger.info(f"No range queries found in workload")
    return []

def execute_range_query(data_file, query_file, range_query_output_path, test_file="test-rtree-RTreeQuery", index_name="tree"):

    global logger

    logger.info(f"execute_range_query: data_file:{data_file} query_file:{query_file} range_query_output_path:{range_query_output_path} test_file:{test_file}")

    # if RUN_EXHAUSTIVE_SEARCH:
    #     command = f"{test_file} {query_file} {INDEX_PATH}/{index_name} intersection {BUFFER} > {INDEX_PATH}/res"
    # else:
    command = f"{test_file} {query_file} {INDEX_PATH}/{index_name} intersection {BUFFER}"

    logger.info(f"execute_range_query: {command}")

    # result = subprocess.run(command, shell=True, check=True, stderr=subprocess.PIPE, text=True)
    result, elapsed_time_ns_range = execute_command_with_err(command)
    
    os.makedirs(os.path.dirname(range_query_output_path), exist_ok=True)

    with open(range_query_output_path, "w") as f:
        if result:
            f.write(result.stderr)
        f.write(f"Elapsed Time: {elapsed_time_ns_range}\n")

    # if RUN_EXHAUSTIVE_SEARCH:
    #     run_exhaustive_search(data_file, query_file, query_type="range")
    
    logger.info("Finish range query")


def run_cost_function(sfc_type, data_file_name, range_queries, baseline_config, dim):
    global logger
    logger.info(f"run_cost_function: data_file_name:{data_file_name} baseline_config:{baseline_config}")
    data_file_prefix = data_file_name.rstrip('.csv')

    for range_query_file_name in range_queries:

        range_query_file_name_prefix = range_query_file_name.rstrip('.csv')

        # Read CSV file
        range_query_file_name_absolute = os.path.join(QUERY_PATH, range_query_file_name)
        df = pd.read_csv(range_query_file_name_absolute, header=None)  # Set header=None to treat all rows as data

        # Convert each row to a Python list
        query_list = df.values.tolist()

        # Print the first few lists
        # for row in list_of_lists[:5]:  # Print first 5 rows
        #     print(row)
        bit_num = baseline_config.get("bit_num", 32)
        page_size = baseline_config.get("page_size", 100)
        is_rank_space = baseline_config.get("is_rank_space", False)
        parameter_m = baseline_config.get("parameter_m", 0.01)
        scaled_m = int(pow(2, bit_num) * parameter_m)
        candidate_result = baseline_config.get("candidate_result", 100)

        query_estimation_output_path = QUERY_ESTIMATION_OUTPUT_PATH.format(
            type=sfc_type,
            data_file_prefix=data_file_prefix,
            range_query_prefix=range_query_file_name_prefix,
            bit_num=bit_num,
            page_size=page_size,
            dim=dim,
            parameter_m=parameter_m,
            is_rank_space=is_rank_space
        )

        os.makedirs(os.path.dirname(query_estimation_output_path), exist_ok=True)

        start_time_ns = time.perf_counter_ns()
        cost = measure_sfc(sfc_type, query_list, bit_num, dim, is_rank_space, candidate_result, page_size, scaled_m)
        elapsed_time_ns_range = time.perf_counter_ns() - start_time_ns

        logger.info(f"Cost: {cost}")

        with open(query_estimation_output_path, "w") as f:
            if cost:
                f.write(f"Cost: {cost}\n")
            f.write(f"Elapsed time: {elapsed_time_ns_range}\n")

        query_estimation_output_path = QUERY_ESTIMATION_OUTPUT_PATH.format(
            type="sota",
            data_file_prefix=data_file_prefix,
            range_query_prefix=range_query_file_name_prefix,
            bit_num=bit_num,
            page_size=page_size,
            dim=dim,
            parameter_m=parameter_m,
            is_rank_space=is_rank_space
        )

        os.makedirs(os.path.dirname(query_estimation_output_path), exist_ok=True)

        start_time_ns = time.perf_counter_ns()
        sota_cost = worst_case_bound_sfc(query_list, bit_num, candidate_result, page_size, dim)
        elapsed_time_ns_range = time.perf_counter_ns() - start_time_ns
        logger.info(f"SOTA Cost: {sota_cost}")

        if not os.path.exists(query_estimation_output_path):

            with open(query_estimation_output_path, "w") as f:
                if cost:
                    f.write(f"Cost: {sota_cost}\n")
                f.write(f"Elapsed time: {elapsed_time_ns_range}\n")


def run_spatialindex(sfc_type, data_file_name, range_queries, baseline_config, dim):

    global logger
    logger.info(f"run_spatialindex: data_file_name:{data_file_name} baseline_config:{baseline_config}")
    try:
        data_file_prefix = data_file_name.rstrip('.csv')
        ablosute_data_file_name = os.path.join(DATASET_PATH, data_file_name)

        page_size = baseline_config.get("page_size", 100)
        fill_factor = baseline_config.get("fill_factor", 1.0)
        bit_num = baseline_config.get("bit_num", 20)
        is_rank_space = baseline_config.get("is_rank_space", False)

        sfc_output_default = SFC_OUTPUT_FILE.format(
            type=sfc_type,
            data_file_prefix=data_file_prefix,
            bit_num=bit_num,
            is_rank_space=is_rank_space,
            dim=dim
        )

        sfc_output_absolute = os.path.join(SFC_OUTPUT_PATH, sfc_output_default)

        if not os.path.exists(sfc_output_absolute):
            logger.info(f"{sfc_output_default} NOT exists")

        # transform_command = f"python tools/sfcs.py {ablosute_data_file_name} {ablosute_data_file_name} {bit_num} {sfc_output_absolute}"
        transform_command = f"python tools/order_by_sfcs.py --absolute_data_file_name {ablosute_data_file_name} --sfc_type {sfc_type} --bit_num {bit_num} --sfc_output_absolute {sfc_output_absolute}"
        if is_rank_space:
            transform_command += " --is_rank_space"

        elapsed_time_ns_order = execute_command(transform_command)

        # Adapt data
        adapt_data(sfc_output_default)
        adapted_data_file_absolute = os.path.join(ADAPTED_PATH, sfc_output_default)

        # Build Index
        logger.info(f"Starting SFC Rtree bulk load using sorted data: {sfc_output_default}")
        command = f"test-rtree-SFCRTreeBulkLoad {adapted_data_file_absolute} {INDEX_PATH}/{sfc_output_default} {page_size} {fill_factor} {BLOCK_SIZE} {BUFFER}"

        result, elapsed_time_ns_build = execute_command_with_err(command)

        build_output_path = BUILD_OUTPUT_PATH.format(
            type=sfc_type,
            data_file_prefix=data_file_prefix,
            bit_num=bit_num,
            page_size=page_size,
            dim=dim,
            is_rank_space=is_rank_space
        )

        os.makedirs(os.path.dirname(build_output_path), exist_ok=True)

        with open(build_output_path, "w") as f:
            if result:
                f.write(result.stderr)
            f.write(f"Elapsed Order Time: {elapsed_time_ns_order}\n")
            f.write(f"Elapsed Build Time: {elapsed_time_ns_build}\n")
            f.write(f"Tree.dat Size: {os.path.getsize(f'{INDEX_PATH}/{sfc_output_default}.dat')}\n")
            f.write(f"Tree.idx Size: {os.path.getsize(f'{INDEX_PATH}/{sfc_output_default}.idx')}\n")

        for range_query_file_name in range_queries:
            range_query_file_name_prefix = range_query_file_name.rstrip('.csv')
            range_query_output_path = RANGE_QUERY_OUTPUT_PATH.format(
                dim=dim,
                page_size=page_size,
                type=sfc_type,
                data_file_prefix=data_file_prefix,
                range_query_prefix=range_query_file_name_prefix,
                bit_num=bit_num,
                is_rank_space=is_rank_space
            )
            query_file = os.path.join(ADAPTED_PATH, range_query_file_name_prefix)
            execute_range_query(sfc_output_absolute, query_file, range_query_output_path, "test-rtree-RTreeQuery", index_name=sfc_output_default)

    except subprocess.CalledProcessError as e:
        logger.error(f"fail: {e}")


def process_experiment(experiment):

    range_queries = []

    global logger

    # if not experiment['available']:
    if not experiment.get('available', True):
        logger.info(f"experiment not available")
        return

    # Load/Generate Datasets
    data_file_name = load_dataset(experiment['dataset'])

    # Load/Generate Workloads
    for workload in experiment['workloads']:
        range_queries.extend(load_workload(workload, os.path.join(DATASET_PATH, data_file_name)))

    # Adapted Queries
    for file_name in range_queries:
        adapt_query(file_name)
    
    dim = experiment['dataset'].get('dimensions', 2)

    for baseline in experiment['baselines']:
        sfc_type = baseline['name']

        if not baseline.get('available', True):
            logger.info(f"{sfc_type} is not available")
            continue

        # config of a specific baseline
        baseline_config = baseline["config"]

        logger.info(f"-----------------Baseline name: {sfc_type}-----------------")
        logger.info(f"-----------------Baseline config: {baseline_config}-----------------")
        run_spatialindex(sfc_type, data_file_name, range_queries, baseline_config, dim)
        run_cost_function(sfc_type, data_file_name, range_queries, baseline_config, dim)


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