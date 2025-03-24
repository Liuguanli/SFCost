import argparse
import numpy as np
import pandas as pd
import argparse
import os
import struct
import ordering
import df_converter as convertor
from ordering import *


def int_to_n_bits(n, value, bit_num):
    """
    Convert an int64 value to an `bit_num`-bit binary representation.
    - Keeps the `bit_num` most significant bits when `bit_num < 64`.
    - Ensures proper truncation while preserving higher-order bits.
    """
    if not isinstance(value, (int, np.integer)):
        return None  # Skip non-integer values

    # Convert to 64-bit binary (padded with leading zeros)
    bin_repr = format(value & ((1 << n) - 1), f'0{n}b')  # Mask to ensure n-bit
    
    # Keep only the `bit_num` most significant bits
    return bin_repr[:bit_num]


def print_info(args):
    print("Input data file:", args.absolute_data_file_name)
    print("SFC type:", args.sfc_type)
    print("Bit number:", args.bit_num)
    print("Output file:", args.sfc_output_absolute)
    print("Is rank space:", args.is_rank_space)


def order_data_int32(args):

    sfc = create_ordering(args.sfc_type, args.bit_num, args.dim, args.is_rank_space)
    df = pd.read_csv(args.absolute_data_file_name, header=None)

    # convert_to_int32 can be convert_to_int64
    df_converted = convertor.convert_to_int32(df)

    if args.is_rank_space:
        num_columns = df_converted.shape[1]
        rank_columns = []

        df_converted["original_index"] = df_converted.index
        for i in range(num_columns):
            # Sort the DataFrame by current dimension to future dimensions
            sorted_column_indexes = list(range(i, num_columns))
            df_sorted = df_converted.sort_values(by=sorted_column_indexes).reset_index(drop=True)
            # Create a new column that contains the order of data points based on the current dimension sort
            order_column_name = f'dim_{i}_order'
            df_sorted[order_column_name] = df_sorted.index
            rank_columns.append(order_column_name)

            df_converted = df_sorted

        df_converted = df_converted[["original_index"] + rank_columns]

        # Restore the original order
        df_converted = df_converted.sort_values(by="original_index").drop(columns=["original_index"]).reset_index(drop=True)
        df_converted = df_converted[rank_columns]

    df_bits = df_converted.copy()
    for col in df_bits.columns:
        df_bits[col] = df_bits[col].apply(lambda x: int_to_n_bits(32, x, args.bit_num))
    df["sfc_value"] = df_bits.apply(lambda row: sfc.transform(row.tolist()), axis=1)

    sorted_df = df.sort_values(by='sfc_value')
    sorted_df.to_csv(args.sfc_output_absolute, index=False, header=False)


def main():
    # Create the argument parser
    parser = argparse.ArgumentParser(description="Generate space-filling curve representations.")
    
    # Add command-line arguments
    parser.add_argument(
        '--absolute_data_file_name',
        type=str,
        required=True,
        help="The absolute path of the input data file."
    )
    parser.add_argument(
        '--sfc_type',
        type=str,
        choices=['hc', 'zc', 'lc', 'none'],
        required=True,
        help="The type of space-filling curve to use (e.g., hilbert, z-order, morton)."
    )
    parser.add_argument(
        '--bit_num',
        type=int,
        required=True,
        help="The number of bits used for the curve encoding."
    )
    parser.add_argument(
        '--dim',
        type=int,
        default=2,
        help="The dimension dataset."
    )
    parser.add_argument(
        '--is_rank_space',
        action='store_true',
        help="Indicates whether ranke space is enabled for the curve encoding."
    )
    parser.add_argument(
        '--sfc_output_absolute',
        type=str,
        required=True,
        help="The absolute path of the output file for the space-filling curve."
    )

    args = parser.parse_args()
    order_data_int32(args)

if __name__ == "__main__":
    main()

# python tools/order_by_sfcs.py --absolute_data_file_name data/datasets/uniform_10000_2_1.csv --sfc_type zc --bit_num 32 --sfc_output_absolute data/sfc_output/zc_32_uniform_10000_2_1_is_rs_False
# python tools/order_by_sfcs.py --absolute_data_file_name data/datasets/uniform_10000_2_1.csv --sfc_type zc --bit_num 32 --sfc_output_absolute data/sfc_output/zc_32_uniform_10000_2_1_is_rs_True --is_rank_space
# python tools/order_by_sfcs.py --absolute_data_file_name data/datasets/uniform_10000_2_1.csv --sfc_type lc --bit_num 32 --sfc_output_absolute data/sfc_output/lc_32_uniform_10000_2_1_is_rs_False
# python tools/order_by_sfcs.py --absolute_data_file_name data/datasets/uniform_10000_2_1.csv --sfc_type lc --bit_num 32 --sfc_output_absolute data/sfc_output/lc_32_uniform_10000_2_1_is_rs_True --is_rank_space
# python tools/order_by_sfcs.py --absolute_data_file_name data/datasets/uniform_10000_2_1.csv --sfc_type hc --bit_num 32 --sfc_output_absolute data/sfc_output/hc_32_uniform_10000_2_1_is_rs_False
# python tools/order_by_sfcs.py --absolute_data_file_name data/datasets/uniform_10000_2_1.csv --sfc_type hc --bit_num 32 --sfc_output_absolute data/sfc_output/hc_32_uniform_10000_2_1_is_rs_True --is_rank_space