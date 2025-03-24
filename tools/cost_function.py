import pandas as pd
import numpy as np
from hilbertcurve.hilbertcurve import HilbertCurve
from math import sqrt, ceil, log, floor

# TODO: This is a naive way to calculate, but we need to make it more efficient
def my_worst_case_bound_hc(query, m=10, page_size=100, candidate_result=0, d=2):

    dim_low = query[0 : d]
    dim_high = query[d :]

    x = dim_high[0] - dim_low[0]
    y = dim_high[1] - dim_low[1]
    cell_size = ceil(sqrt((x + y) * page_size))
    mapped_dim_low = (ceil(dim_low[0] / cell_size), ceil(dim_low[1] / cell_size))
    mapped_dim_high = (ceil(dim_high[0] / cell_size), ceil(dim_high[1] / cell_size))
    mapped_query = (mapped_dim_low, mapped_dim_high)
    x1, y1 = mapped_dim_low
    x2, y2 = mapped_dim_high
    bit_num = ceil(log(m / cell_size, 2))

    count = 2
    # top bottom left right
    hilbert_curve = HilbertCurve(bit_num, d)
    edge_top = int(2**bit_num - 1)
    for i in range (x1, x2, 1):
        if y1 > 0:
            hc1 = hilbert_curve.distance_from_point([i, y1])
            hc2 = hilbert_curve.distance_from_point([i, y1 - 1])
            if abs(hc1 - hc2) == 1:
                count += 1
        if y2 < edge_top:
            hc1 = hilbert_curve.distance_from_point([i, y2])
            hc2 = hilbert_curve.distance_from_point([i, y2 - 1])
            if abs(hc1 - hc2) == 1:
                count += 1
    for i in range (y1, y2, 1):
        if x1 > 0:
            hc1 = hilbert_curve.distance_from_point([x1, i])
            hc2 = hilbert_curve.distance_from_point([x1 - 1, i])
            if abs(hc1 - hc2) == 1:
                count += 1
        if x2 < edge_top:
            hc1 = hilbert_curve.distance_from_point([x2, i])
            hc2 = hilbert_curve.distance_from_point([x2 - 1, i])
            if abs(hc1 - hc2) == 1:
                count += 1
    return ceil(candidate_result / page_size) + count


def worst_case_bound_sfc(k, B, m, d=2):
    return ceil(k / B) + d * ceil((d * m ** (d - 1)) ** (1.0 / d) / B ** (1- 1.0 / d)) + d


def find_first_one_bit_position(num):
    if num == 0:
        return None
    return (num & -num).bit_length()
    
def find_first_zero_bit_position(num):
    inverted_num = ~num
    if num == -1:
        return None 
    return (inverted_num & -inverted_num).bit_length()

pow_of_two = [int(pow(2, i)) for i in range(128)]

def calculate_rise_pattern(dim_low, dim_high, rise_index):
    """
        a * 2 ^k + (2^{k - 1} - 1) -------> a * 2 ^k + 2^{k - 1}
    """
    # range = [self.dimension_low[rise_dim], self.dimension_high[rise_dim]]
    # start = math.ceil((range[0] - pow(2, rise_index - 1) + 1) / pow(2, rise_index))
    # end = math.floor((range[1] - pow(2, rise_index - 1)) / pow(2, rise_index))
    start = ceil((dim_low - pow_of_two[rise_index - 1] + 1) / pow_of_two[rise_index])
    end = floor((dim_high - pow_of_two[rise_index - 1]) / pow_of_two[rise_index])
    # print(f"Rise_{rise_index} [{dim_low}, {dim_high}] - >", end - start + 1)
    return end - start + 1

def calculate_drop_pattern(dim_low, dim_high, drop_index, bit_num=4):
    """
        a * 2 ^k - 1 -------> (a - 1) * 2^k
    """ 
    if dim_high - dim_low < pow_of_two[drop_index]:
        return 0
    end = floor((dim_high) / pow_of_two[drop_index])
    start = ceil(dim_low / pow_of_two[drop_index]) + 1
    # print(f"Drop_{drop_index} [{dim_low}, {dim_high}] - >", end - start + 1)
    return end - start + 1


def calculate_in_out_zc(query_range, bit_num=4, d=2, pattern_shift=[0,0]):
    query_range = [list(subtuple) for subtuple in query_range]
    dim_low = query_range[0]
    dim_high = query_range[1]
    count = 0
    count_reverse = 0
    pruned = 0

    first_one_bit_pos = find_first_one_bit_position(dim_low[1])
    # print("first_one_bit_pos", first_one_bit_pos)
    temp = 0
    for i in range(first_one_bit_pos, bit_num, 1):
        res = calculate_rise_pattern(dim_low[0], dim_high[0], i + 1)
        # print(f"R_{i + 1}^x, D_{i}^y", res)
        if i == 0:
            pruned += res
            res = 0
        temp += res
    count += temp
    # print("----------------x bottom----------------", temp)
    
    rise_pattern = find_first_one_bit_position(dim_low[1])
    number_of_corresponding_drop_pattern1 = calculate_drop_pattern(dim_low[0], dim_high[0]+ pow_of_two[rise_pattern], rise_pattern, bit_num)
    count_reverse += number_of_corresponding_drop_pattern1

    first_zero_bit_pos = find_first_zero_bit_position(dim_high[1])
    # print("first_zero_bit_pos", first_zero_bit_pos)
    temp = 0
    for i in range(first_zero_bit_pos, bit_num, 1):
        res = calculate_rise_pattern(dim_low[0] - 1, dim_high[0], i + 1)
        # print(f"R_{i + 1}^x, D_{i}^y", res)
        if i == 0:
            pruned += res
            res = 0
        temp += res
    count += temp
    # print("----------------x up----------------", temp)

    rise_pattern = find_first_one_bit_position(dim_high[1] + 1)
    number_of_corresponding_drop_pattern2 = calculate_drop_pattern(dim_low[0] - pow_of_two[rise_pattern] + 1, dim_high[0]+1, rise_pattern, bit_num)
    count_reverse += number_of_corresponding_drop_pattern2

    first_one_bit_pos = find_first_one_bit_position(dim_low[0])
    # print("first_one_bit_pos", first_one_bit_pos)
    temp = 0
    for i in range(first_one_bit_pos, bit_num + 1, 1):
        res = calculate_rise_pattern(dim_low[1], dim_high[1], i)  #here plus 1 is to shift right 1 to fit inside to bottom.
        # print(f"D_{i}^x, R_{i}^y", res)
        # if i == 1:
        #     pruned += res
        #     res = 0
        temp += res
    count += temp
    # print("----------------y left----------------", temp)

    rise_pattern = find_first_one_bit_position(dim_low[0])
    number_of_corresponding_drop_pattern3 = calculate_drop_pattern(dim_low[1], dim_high[1] + 1, rise_pattern-1, bit_num)
    if rise_pattern == 1:
        pruned += number_of_corresponding_drop_pattern3
        number_of_corresponding_drop_pattern3 = 0
    count_reverse += number_of_corresponding_drop_pattern3


    first_zero_bit_pos = find_first_zero_bit_position(dim_high[0])
    # print("first_zero_bit_pos", first_zero_bit_pos)
    temp = 0
    for i in range(first_zero_bit_pos, bit_num + 1, 1):
        res = calculate_rise_pattern(dim_low[1], dim_high[1], i)
        # print(f"D_{i}^x, R_{i}^y", res)
        # if i == 1:
        #     pruned += res
        #     res = 0
        temp += res
    count += temp
    # print("----------------y right----------------", temp)

    rise_pattern = find_first_one_bit_position(dim_high[0] + 1)
    number_of_corresponding_drop_pattern4 = calculate_drop_pattern(dim_low[1]- pow_of_two[rise_pattern - 1] + 1, dim_high[1] + 1, rise_pattern-1, bit_num)
    if rise_pattern == 1:
        pruned += number_of_corresponding_drop_pattern4
        number_of_corresponding_drop_pattern4 = 0
    count_reverse += number_of_corresponding_drop_pattern4

    return count + count_reverse + pruned


def my_worst_case_bound_zc(query, m=10, page_size=100, candidate_result=0, d=2):
    # 1. scale query to our space, 
    # need to find the mapped query start point and end point. 
    # need to give correct bit_num 
    dim_low = query[0 : d]
    dim_high = query[d: ]
    x = dim_high[0] - dim_low[0]
    y = dim_high[1] - dim_low[1]
    cell_size = ceil(sqrt((x + y) * page_size))
    mapped_dim_low = (ceil(dim_low[0] / cell_size), ceil(dim_low[1] / cell_size))
    mapped_dim_high = (ceil(dim_high[0] / cell_size), ceil(dim_high[1] / cell_size))
    mapped_query = (mapped_dim_low, mapped_dim_high)
    bit_num = ceil(log(m / cell_size, 2))
    return ceil(candidate_result / page_size) + calculate_in_out_zc(mapped_query, bit_num, 2)


def calculate_in_out_hc(query_range, bit_num=4, d=2, pattern_shift=[0,0]):
    return 1


def calculate_in_out_lc(query_range, bit_num=4, d=2, pattern_shift=[0,0]):
    return 1


def my_worst_case_bound_lc(query, m=10, page_size=100, candidate_result=0, d=2):
    # 1. scale query to our space, 
    # need to find the mapped query start point and end point. 
    # need to give correct bit_num 
    dim_low = query[0 : d]
    dim_high = query[d: ]
    x = dim_high[0] - dim_low[0]
    y = dim_high[1] - dim_low[1]
    cell_size = ceil(sqrt((x + y) * page_size))
    mapped_dim_low = (ceil(dim_low[0] / cell_size), ceil(dim_low[1] / cell_size))
    mapped_dim_high = (ceil(dim_high[0] / cell_size), ceil(dim_high[1] / cell_size))
    mapped_query = (mapped_dim_low, mapped_dim_high)
    bit_num = ceil(log(m / cell_size, 2))
    return ceil(candidate_result / page_size) + calculate_in_out_lc(mapped_query, bit_num, 2)


def measure_sfc(sfc_type, query, bit_num, dim, is_rank_space, page_size=100, m=10):

    if sfc_type == 'zc':
        return my_worst_case_bound_zc(query, m=m, page_size=page_size, candidate_result=0, d=dim)
    elif sfc_type == 'lc':
        return my_worst_case_bound_lc(query, m=m, page_size=page_size, candidate_result=0, d=dim)
    elif sfc_type == 'hc':
        return my_worst_case_bound_hc(query, m=m, page_size=page_size, candidate_result=0, d=dim)
    else:
        raise ValueError(f"Unknown sfc type: {sfc_type}")

def measure_sfc_hudi(sfc_type, query, bit_num, dim, is_rank_space, page_size=100, m=10):

    return 1
    dim_low = query[0 : dim]
    dim_high = query[dim: ]
    x = dim_high[0] - dim_low[0]
    y = dim_high[1] - dim_low[1]
    cell_size = ceil(sqrt((x + y) * page_size))
    mapped_dim_low = (ceil(dim_low[0] / cell_size), ceil(dim_low[1] / cell_size))
    mapped_dim_high = (ceil(dim_high[0] / cell_size), ceil(dim_high[1] / cell_size))
    mapped_query = (mapped_dim_low, mapped_dim_high)
    
    if sfc_type == 'zc':
        return 1
        # return calculate_in_out_zc(mapped_query, bit_num, 2)
    elif sfc_type == 'lc':
        return calculate_in_out_lc(mapped_query, bit_num, 2)
    elif sfc_type == 'hc':
        return calculate_in_out_hc(mapped_query, bit_num, 2)
    else:
        raise ValueError(f"Unknown sfc type: {sfc_type}")


# Example usage (if running this file directly)
if __name__ == "__main__":
    # Generate sample data (3D space)
    df_sample = pd.DataFrame({
        "x": np.random.randint(0, 16, size=100),
        "y": np.random.randint(0, 16, size=100),
        "z": np.random.randint(0, 16, size=100)
    })

    bit_num = 4  # Example bit resolution
    dim = 3  # 3D space
    is_rank_space = True  # Example setting
