import pandas as pd
import numpy as np
from hilbertcurve.hilbertcurve import HilbertCurve
from math import sqrt, ceil, log, floor
import math
import warnings


def _crossing_curve(kind, bit_num, d, axis_order=None):
    from sfc_crossings import Curve

    if type(d) is not int or not 2 <= d <= 6:
        raise ValueError("crossing dimensions must be an integer in [2, 6]")
    if kind == "hc":
        return Curve.hilbert(bits=bit_num, dimensions=d)
    if kind == "zc":
        return Curve.z_order(bits=(bit_num,) * d, axis_order=axis_order)
    if kind == "lc":
        return Curve.linear(bits=(bit_num,) * d, axis_order=axis_order)
    raise ValueError("unknown crossing curve: " + kind)


def _inclusive_crossing_box(query_range, d):
    from sfc_crossings import inclusive_cell_bounds

    if not isinstance(query_range, (tuple, list)) or len(query_range) != 2:
        raise ValueError("expected (lower, upper) inclusive cell bounds")
    box = inclusive_cell_bounds(*query_range)
    if len(box[0]) != d:
        raise ValueError("inclusive cell bounds must have dimension d")
    return box


def _crossing_migration_notice(name):
    warnings.warn(
        name + " now returns exact endpoint-membership crossings from the C library "
        "(outside-to-outside passages count 0); "
        "the prior calculation is available as " + name + "_reference",
        FutureWarning, stacklevel=3,
    )

def worst_case_bound_sfc(query_list, bit_num=32, candidate_result=0, page_size=100,  d=2):
    # TODO This follows the Paper xxx Lemma xxx 

    scale_factor = pow(2, bit_num)
    # scaled_query_list = [
    #     [int(x * scale_factor) for x in query]
    #     for query in query_list
    # ]

    x = (query_list[0][d] - query_list[0][0]) * scale_factor
    y = (query_list[0][d+1] - query_list[0][1]) * scale_factor
    # cell_size = ceil(sqrt(x + y) * page_size)
    # query_range_length = ceil(x / cell_size)
    query_range_length = ceil(sqrt(x * y))
    # print(x, y, cell_size, query_range_length)
    each_cost = ceil(candidate_result / page_size) + d * ceil((d * query_range_length ** (d - 1)) ** (1.0 / d) / page_size ** (1- 1.0 / d)) + d
    return each_cost * len(query_list)


def calculate_in_out_hc(query_range, bit_num=4, d=2, pattern_shift=[0,0]):
    return 1

def is_repeated_pattern(s1, s2):

    if len(s1) == 0:
        return False

    m = len(s2) // len(s1)
    
    if len(s2) != m * len(s1):
        return False

    repeated_s1 = s1 * m

    return repeated_s1 == s2


def is_one(nums=[[],[]]):
    if abs(nums[0][1] - nums[0][0]) == 1 and abs(nums[0][1] - nums[1][1]) == 1 and abs(nums[1][1] - nums[1][0]) == 1:
        return True
    return False


def is_two(nums=[[],[]]):
    if abs(nums[0][0] - nums[1][0]) == 1 and abs(nums[1][1] - nums[0][1]) == 1 and abs(nums[1][1] - nums[1][0]) == 1:
        return True
    return False


def is_three(nums=[[],[]]):
    if abs(nums[0][0] - nums[1][0]) == 1 and abs(nums[0][0] - nums[0][1]) == 1 and abs(nums[1][1] - nums[1][0]) == 1:
        return True
    return False


def is_four(nums=[[],[]]):
    if abs(nums[0][0] - nums[1][0]) == 1 and abs(nums[1][1] - nums[0][1]) == 1 and abs(nums[0][1] - nums[0][0]) == 1:
        return True
    return False

# def pattern_print(dim_val, p=5, n=2):
#     hilbert_curve = HilbertCurve(p, n)
    
#     start = 0
#     end = 2**p - 1
#     pre_repeat_pattern = ""
#     current_repeat_pattern = ""
#     temp_str = ""
#     for i in range(start, end, 2):
#         # print(f"pattern_print [{start}, {end}] i:{i}")

#         num1 = hilbert_curve.distances_from_points([[i, dim_val - 1]])[0]
#         num2 = hilbert_curve.distances_from_points([[i, dim_val]])[0]
#         num3 = hilbert_curve.distances_from_points([[i + 1, dim_val - 1]])[0]
#         num4 = hilbert_curve.distances_from_points([[i + 1, dim_val]])[0]
#         # else:
#         #     num1 = hilbert_curve.distances_from_points([[i, dim_val]])[0]
#         #     num2 = hilbert_curve.distances_from_points([[i, dim_val + 1]])[0]
#         #     num3 = hilbert_curve.distances_from_points([[i + 1, dim_val]])[0]
#         #     num4 = hilbert_curve.distances_from_points([[i + 1, dim_val + 1]])[0]
#         nums = [[num1, num2], [num3, num4]]
#         h_pattern = 0
#         if is_one(nums):
#             h_pattern = 1
#         if is_two(nums):
#             h_pattern = 2
#         if is_three(nums):
#             h_pattern = 3
#         if is_four(nums):
#             h_pattern = 4
#         # print(nums, h_pattern)

#         # print(h_pattern, end=' ')
#         # front_patterns.append(h_pattern)
#         temp_str += str(h_pattern)

#         if len(temp_str) % 2 == 0 and len(temp_str) >= 4:
#             # parts = [str(i) for i in front_patterns]
#             # result = ''.join(map(str, front_patterns))
#             half_str = len(temp_str) // 2
#             s1 = temp_str[:half_str]
#             s2 = temp_str[half_str:]
#             current_repeat_pattern = s1
                    
#             if s1 == s2 and not is_repeated_pattern(pre_repeat_pattern, current_repeat_pattern):
#                 # print("repeat pattern:", s1)
#                 # print("all current string:", temp_str)
#                 # print(f"Total length: {2**(p-1)}", f"Current length: {len(temp_str)}")
#                 pre_repeat_pattern = s1

#             if is_repeated_pattern(pre_repeat_pattern, current_repeat_pattern):
#                 m = len(current_repeat_pattern) // len(pre_repeat_pattern)
#                 # print("is_repeated_pattern? ", m, pre_repeat_pattern)
#                 if m > 3:
#                     # print(f"repeat {m} times, STOP!")
#                     print(f"pattern_print [{start}, {end}] i:{i} , m:{m}, dim_val: {dim_val}")

#                     return pre_repeat_pattern
#     return pre_repeat_pattern

def pattern_print(dim_vals, p=5, n=2):
    hilbert_curve = HilbertCurve(p, n)

    start = 0
    end = 2**p - 1

    # Initialize pattern states for each dim_val
    pre_repeat_patterns = [""] * len(dim_vals)
    temp_strs = [""] * len(dim_vals)

    finist_list = []

    for i in range(start, end, 2):
        for idx, dim_val in enumerate(dim_vals):
            if len(finist_list) == len(dim_vals):
                return pre_repeat_patterns
            if idx in finist_list:
                continue  # Skip points already checked
            try:
                num1 = hilbert_curve.distances_from_points([[i, dim_val - 1]])[0]
                num2 = hilbert_curve.distances_from_points([[i, dim_val]])[0]
                num3 = hilbert_curve.distances_from_points([[i + 1, dim_val - 1]])[0]
                num4 = hilbert_curve.distances_from_points([[i + 1, dim_val]])[0]
            except ValueError:
                continue  # Skip invalid coordinates

            nums = [[num1, num2], [num3, num4]]
            h_pattern = 0
            if is_one(nums): h_pattern = 1
            elif is_two(nums): h_pattern = 2
            elif is_three(nums): h_pattern = 3
            elif is_four(nums): h_pattern = 4

            temp_strs[idx] += str(h_pattern)

            cur_temp = temp_strs[idx]
            if len(cur_temp) % 2 == 0 and len(cur_temp) >= 4:
                half = len(cur_temp) // 2
                s1 = cur_temp[:half]
                s2 = cur_temp[half:]
                current_repeat_pattern = s1
                pre = pre_repeat_patterns[idx]

                # Update if a new repeat pattern is found
                if s1 == s2 and not is_repeated_pattern(pre, current_repeat_pattern):
                    pre_repeat_patterns[idx] = s1

                # Check if the pattern is repeated multiple times
                if is_repeated_pattern(pre, current_repeat_pattern):
                    m = len(current_repeat_pattern) // len(pre)
                    if m > 1:
                        # print(f"pattern_print [{start}, {end}] i:{i}, m:{m}, dim_val: {dim_val}, already done:{len(finist_list)}")
                        # Optionally stop early per dim_val (not implemented here)
                        finist_list.append(idx)
    return pre_repeat_patterns


# def connection_print(dim_val, p=5, n=2):
#     hilbert_curve = HilbertCurve(p, n)
    
#     start = 0
#     end = 2**p - 1
#     front_patterns = []
#     pre_repeat_pattern = ""
#     current_repeat_pattern = ""
#     temp_str = ""
#     for i in range(start, end, 1):

#         # print(f"connection_print i:{i}")

#         num1 = hilbert_curve.distances_from_points([[i, dim_val - 1]])[0]
#         num2 = hilbert_curve.distances_from_points([[i, dim_val]])[0]

#         connection_pattern = 1 if abs(num1 - num2) == 1 else 0

#         # print(connection_pattern, end=' ')
#         # front_patterns.append(connection_pattern)
#         temp_str += str(connection_pattern)

#         if len(temp_str) % 2 == 0 and len(temp_str) >= 4:
#             # parts = [str(i) for i in front_patterns]
#             # result = ''.join(map(str, front_patterns))
#             half_str = len(temp_str) // 2
#             s1 = temp_str[:half_str]
#             s2 = temp_str[half_str:]
#             current_repeat_pattern = s1
                    
#             if s1 == s2 and not is_repeated_pattern(pre_repeat_pattern, current_repeat_pattern):
#                 # print("repeat pattern:", s1)
#                 # print("all current string:", temp_str)
#                 # print(f"Total length: {2**(p-1)}", f"Current length: {len(temp_str)}")
#                 pre_repeat_pattern = s1

#             if is_repeated_pattern(pre_repeat_pattern, current_repeat_pattern):
#                 m = len(current_repeat_pattern) // len(pre_repeat_pattern)
#                 if m > 3:
#                     # print(f"repeat {m} times, STOP!")
#                     print(f"pattern_print [{start}, {end}] i:{i} , m:{m}, dim_val: {dim_val}")
#                     return pre_repeat_pattern
#     return pre_repeat_pattern

def connection_print(dim_vals, p=5, n=2):
    hilbert_curve = HilbertCurve(p, n)

    start = 0
    end = 2**p - 1

    # Initialize per-dim_val state
    pre_repeat_patterns = [""] * len(dim_vals)
    temp_strs = [""] * len(dim_vals)

    finist_list = []

    for i in range(start, end, 1):
        for idx, dim_val in enumerate(dim_vals):
            if len(finist_list) == len(dim_vals):
                return pre_repeat_patterns
            if idx in finist_list:
                continue  # Skip points already checked
            try:
                num1 = hilbert_curve.distances_from_points([[i, dim_val - 1]])[0]
                num2 = hilbert_curve.distances_from_points([[i, dim_val]])[0]
            except ValueError:
                continue  # Skip invalid points

            connection_pattern = 1 if abs(num1 - num2) == 1 else 0
            temp_strs[idx] += str(connection_pattern)

            cur_temp = temp_strs[idx]
            if len(cur_temp) % 2 == 0 and len(cur_temp) >= 4:
                half = len(cur_temp) // 2
                s1 = cur_temp[:half]
                s2 = cur_temp[half:]
                current_repeat_pattern = s1
                pre = pre_repeat_patterns[idx]

                if s1 == s2 and not is_repeated_pattern(pre, current_repeat_pattern):
                    pre_repeat_patterns[idx] = s1

                if is_repeated_pattern(pre, current_repeat_pattern):
                    m = len(current_repeat_pattern) // len(pre)
                    if m > 1:
                        # print(f"connection_print [{start}, {end}] i:{i}, m:{m}, dim_val: {dim_val}, already done:{len(finist_list)}")
                        # Optionally stop early per dim_val
                        # continue
                        finist_list.append(idx)
    return pre_repeat_patterns

# def calculate_in_out_hilbert_edge(dim_val, range, p=4, n=2):
#     print("calculate_in_out_hilbert_edge")
#     x1, x2 = range
#     count = 0
#     if dim_val % 2 == 0:
#         conn_repeat_str = connection_print(dim_val, p=p, n=n)
#         repeat_len = len(conn_repeat_str)
#         print("calculate_in_out_hilbert_edge: repeat_len: ", repeat_len)

#         start = x1 // repeat_len
#         start_remainder = x1 - start * repeat_len
#         end = x2 // repeat_len
#         end_remainder = x2 - end * repeat_len
#         count_1_in_middle = conn_repeat_str.count('1') * (end - start - 1)
#         count_1_in_start_remainder = conn_repeat_str[start_remainder:].count('1')
#         count_1_in_end_remainder = conn_repeat_str[:end_remainder].count('1')
#         # print(count_1_in_middle, count_1_in_start_remainder, count_1_in_end_remainder)
        
#         count += count_1_in_middle + count_1_in_start_remainder + count_1_in_end_remainder
#     else:
#         pattern_repeat_str = pattern_print(dim_val, p=p, n=n)
#         print("calculate_in_out_hilbert_edge: pattern_repeat_str: ", pattern_repeat_str)
        
#         repeat_len = len(pattern_repeat_str) * 2
#         start = x1 // repeat_len
#         start_remainder = x1 - start * repeat_len
#         end = x2 // repeat_len
#         end_remainder = x2 - end * repeat_len
#         count_1_in_middle = pattern_repeat_str.count('1') * (end - start - 1) * 2
#         count_2_in_middle = pattern_repeat_str.count('2') * (end - start - 1) * 1
#         count_3_in_middle = pattern_repeat_str.count('3') * (end - start - 1) * 2
#         count_4_in_middle = pattern_repeat_str.count('4') * (end - start - 1) * 1
        
#         # print(count_1_in_middle, count_2_in_middle, count_3_in_middle, count_4_in_middle)
        
#         count += count_1_in_middle + count_2_in_middle + count_3_in_middle + count_4_in_middle
        
#         start_index = math.ceil(start_remainder / 2)
#         start_remainder_str = pattern_repeat_str[start_index:]
#         # print("start_remainder_str", start_remainder_str)
#         count_1_in_start_remainder = start_remainder_str.count('1') * 2
#         count_2_in_start_remainder = start_remainder_str.count('2') * 1
#         count_3_in_start_remainder = start_remainder_str.count('3') * 2
#         count_4_in_start_remainder = start_remainder_str.count('4') * 1

#         count += count_1_in_start_remainder + count_2_in_start_remainder + count_3_in_start_remainder + count_4_in_start_remainder

#         # print(count_1_in_start_remainder, count_2_in_start_remainder, count_3_in_start_remainder, count_4_in_start_remainder)
        
#         end_index = end_remainder // 2
#         end_remainder_str = pattern_repeat_str[:end_index]
#         # print("end_remainder_str", end_remainder_str)
#         count_1_in_end_remainder = end_remainder_str.count('1') * 2
#         count_2_in_end_remainder = end_remainder_str.count('2') * 1
#         count_3_in_end_remainder = end_remainder_str.count('3') * 2
#         count_4_in_end_remainder = end_remainder_str.count('4') * 1

#         count += count_1_in_end_remainder + count_2_in_end_remainder + count_3_in_end_remainder + count_4_in_end_remainder

#         # print(count_1_in_end_remainder, count_2_in_end_remainder, count_3_in_end_remainder, count_4_in_end_remainder)
        
#         # print("1111111111111111111:", count)
        
#         if x1 % 2 == 1:
#             edge_str = pattern_repeat_str[start_index - 1:start_index]
#             edge_case_1 = edge_str.count('1') * 1
#             edge_case_2 = edge_str.count('2') * 1
#             edge_case_3 = edge_str.count('3') * 1
#             edge_case_4 = edge_str.count('4') * 0
            
#             bottom = edge_case_1 + edge_case_2 + edge_case_3 + edge_case_4
#             count += bottom

#         #     print("edge case 1:", bottom)
#         # print("22222222222222222:", count)

#         if x2 % 2 == 1:
#             edge_str = pattern_repeat_str[end_index:end_index + 1]
#             edge_case_1 = edge_str.count('1') * 1
#             edge_case_2 = edge_str.count('2') * 0
#             edge_case_3 = edge_str.count('3') * 1
#             edge_case_4 = edge_str.count('4') * 1

#             top = edge_case_1 + edge_case_2 + edge_case_3 + edge_case_4
#             count += top
#         #     print("edge case 2:", top)
#         # print("333333333333333333333:", count)
        
#         # print("calculate_in_out_hilbert_edge:", count)
#     return count

def calculate_in_out_hilbert_edge_reference(dim_vals, ranges, p=4, n=2):
    # print("calculate_in_out_hilbert_edge (batched)")
    total_count = 0

    conn_repeat_list = connection_print([dv for dv in dim_vals if dv % 2 == 0], p=p, n=n)
    pattern_repeat_list = pattern_print([dv for dv in dim_vals if dv % 2 == 1], p=p, n=n)

    conn_idx = 0
    pattern_idx = 0

    for dim_val, (x1, x2) in zip(dim_vals, ranges):
        count = 0

        if dim_val % 2 == 0:
            conn_repeat_str = conn_repeat_list[conn_idx]
            conn_idx += 1

            repeat_len = len(conn_repeat_str)

            if repeat_len == 0:
                continue
            # print(f"dim_val={dim_val}: conn_repeat_str len={repeat_len}")

            start = x1 // repeat_len
            start_rem = x1 % repeat_len
            end = x2 // repeat_len
            end_rem = x2 % repeat_len

            count += conn_repeat_str.count('1') * (end - start - 1)
            count += conn_repeat_str[start_rem:].count('1')
            count += conn_repeat_str[:end_rem].count('1')

        else:
            pattern_str = pattern_repeat_list[pattern_idx]
            pattern_idx += 1

            # print(f"dim_val={dim_val}: pattern_repeat_str={pattern_str}")
            repeat_len = len(pattern_str) * 2

            if repeat_len == 0:
                continue

            start = x1 // repeat_len
            start_rem = x1 % repeat_len
            end = x2 // repeat_len
            end_rem = x2 % repeat_len

            count += pattern_str.count('1') * (end - start - 1) * 2
            count += pattern_str.count('2') * (end - start - 1) * 1
            count += pattern_str.count('3') * (end - start - 1) * 2
            count += pattern_str.count('4') * (end - start - 1) * 1

            start_idx = math.ceil(start_rem / 2)
            end_idx = end_rem // 2

            start_str = pattern_str[start_idx:]
            end_str = pattern_str[:end_idx]

            count += start_str.count('1') * 2 + start_str.count('2') + start_str.count('3') * 2 + start_str.count('4')
            count += end_str.count('1') * 2 + end_str.count('2') + end_str.count('3') * 2 + end_str.count('4')

            if x1 % 2 == 1 and start_idx - 1 >= 0:
                edge_str = pattern_str[start_idx - 1:start_idx]
                count += edge_str.count('1') + edge_str.count('2') + edge_str.count('3')

            if x2 % 2 == 1:
                edge_str = pattern_str[end_idx:end_idx + 1]
                count += edge_str.count('1') + edge_str.count('3') + edge_str.count('4')

        total_count += count

    return total_count


def calculate_in_out_hilbert_reference(query_list, p=4, n=2):
    hilbert_curve = HilbertCurve(p, n)
    edge_top = int(2**p - 1)

    count = 0

    # Prepare input lists for edge handling
    bottom_y = []
    bottom_x_ranges = []

    top_y = []
    top_x_ranges = []

    left_y = []
    left_x_ranges = []

    right_y = []
    right_x_ranges = []

    for query in query_list:
        dim_low, dim_high = query
        x1, y1 = dim_low
        x2, y2 = dim_high

        # bottom edge
        if y1 > 0:
            bottom_y.append(y1)
            bottom_x_ranges.append((x1, x2))

        # top edge
        if y2 < edge_top:
            top_y.append(y2)
            top_x_ranges.append((x1, x2))

        # left edge (rotate)
        if x1 > 0:
            left_y.append(2**p - x2)
            left_x_ranges.append((y1, y2))

        # right edge (rotate)
        if x2 < edge_top:
            right_y.append(2**p - x1)
            right_x_ranges.append((y1, y2))

    # Batch-call edge functions if lists are non-empty
    if bottom_y:
        count += calculate_in_out_hilbert_edge_reference(bottom_y, bottom_x_ranges, p=p, n=n)

    if top_y:
        count += calculate_in_out_hilbert_edge_reference(top_y, top_x_ranges, p=p, n=n)

    if left_y:
        count += calculate_in_out_hilbert_edge_reference(left_y, left_x_ranges, p=p+1, n=n)

    if right_y:
        count += calculate_in_out_hilbert_edge_reference(right_y, right_x_ranges, p=p+1, n=n)

    return count


def calculate_in_out_hilbert(query_list, p=4, n=2):
    """Sum native crossings for boxes with literal lower/upper boundaries."""
    _crossing_migration_notice("calculate_in_out_hilbert")
    return sum(_crossing_curve("hc", p, n).count_many(query_list))


def calculate_in_out_hilbert_edge(dim_vals, ranges, p=4, n=2):
    """Count finite horizontal Hilbert sides using three native cuts per side."""
    if n != 2:
        raise ValueError("the horizontal-side adapter is 2D; use Curve.count for ND boxes")
    if len(dim_vals) != len(ranges):
        raise ValueError("each boundary must have one tangential interval")
    _crossing_migration_notice("calculate_in_out_hilbert_edge")
    curve = _crossing_curve("hc", p, n)
    side = 1 << p
    boxes = []
    for boundary, (low, high) in zip(dim_vals, ranges):
        boxes.extend((
            ((low, 0), (high, boundary)),
            ((low, boundary), (high, side)),
            ((low, 0), (high, side)),
        ))
    values = curve.endpoint_transitions_many(boxes)
    # For adjacent disjoint sets, cut(A)+cut(B)-cut(A union B)=2*edges(A,B).
    return sum((values[i] + values[i + 1] - values[i + 2]) // 2
               for i in range(0, len(values), 3))

# def calculate_in_out_hilbert(query, p=4, n=2):
    
#     dim_low, dim_high = query

#     x1, y1 = dim_low
#     x2, y2 = dim_high
#     hilbert_curve = HilbertCurve(p, n)
#     edge_top = int(2**p - 1)

#     count = 0

#     if y1 > 0:
#         bottom = calculate_in_out_hilbert_edge(y1, (x1, x2), p=p, n=n)
#         count += bottom
#         # print("-----------bottom", bottom)
        
#     if y2 < edge_top:
#         top = calculate_in_out_hilbert_edge(y2, (x1, x2), p=p, n=n)
#         count += top
#         # print("-----------top", top)
        
            
#     # y 轴 不是很好做，那么我们就旋转之后 再做，因为旋转之后就可以利用x轴的特性去做了。。。。
        
#     if x1 > 0:
#         left = calculate_in_out_hilbert_edge(2**p - x2, (y1, y2), p=p+1, n=n)
#         count += left
#         # print("-----------left", left)
        
    
#     if x2 < edge_top:
#         right = calculate_in_out_hilbert_edge(2**p - x1, (y1, y2), p=p+1, n=n)
#         count += right
#         # print("-----------right", right)

#     return count


def count_move_in_out_reference(query, query_range_length=10, page_size=100, d=2):
    dim_low = query[0 : d]
    dim_high = query[d :]

    x = dim_high[0] - dim_low[0]
    y = dim_high[1] - dim_low[1]
    cell_size = ceil(sqrt(x + y) * page_size)
    mapped_dim_low = (ceil(dim_low[0] / cell_size), ceil(dim_low[1] / cell_size))
    mapped_dim_high = (ceil(dim_high[0] / cell_size), ceil(dim_high[1] / cell_size))
    mapped_query = (mapped_dim_low, mapped_dim_high)
    x1, y1 = mapped_dim_low
    x2, y2 = mapped_dim_high
    bit_num = ceil(log(query_range_length / cell_size, 2))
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

    return count


def count_move_in_out(query, query_range_length=10, page_size=100, d=2):
    """Retain legacy 2D query scaling, then count exact crossings in C."""
    if d != 2:
        raise ValueError("legacy page scaling is 2D; use Curve.count for ND boxes")
    _crossing_migration_notice("count_move_in_out")
    dim_low, dim_high = query[:d], query[d:]
    x, y = dim_high[0] - dim_low[0], dim_high[1] - dim_low[1]
    cell_size = ceil(sqrt(x + y) * page_size)
    lower = tuple(ceil(value / cell_size) for value in dim_low)
    upper = tuple(ceil(value / cell_size) for value in dim_high)
    bit_num = ceil(log(query_range_length / cell_size, 2))
    return _crossing_curve("hc", bit_num, d).count(lower, upper)


def my_worst_case_bound_hc(query_list, total_bit_num, page_size=100, candidate_result=0, d=2):
    mapped_queries = []

    for query in query_list:
        dim_low = query[0:d]
        dim_high = query[d:]
        x = dim_high[0] - dim_low[0]
        y = dim_high[1] - dim_low[1]
        cell_size = ceil(sqrt(x + y) * page_size)
        mapped_dim_low = (ceil(dim_low[0] / cell_size), ceil(dim_low[1] / cell_size))
        mapped_dim_high = (ceil(dim_high[0] / cell_size), ceil(dim_high[1] / cell_size))
        mapped_queries.append((mapped_dim_low, mapped_dim_high))

    # Estimate bit_num from the first query (assume all are similar)
    x = query_list[0][d] - query_list[0][0]
    y = query_list[0][d+1] - query_list[0][1]
    cell_size = ceil(sqrt(x + y) * page_size)
    bit_num1 = ceil(log(x / cell_size, 2))
    bit_num2 = ceil(log(y / cell_size, 2))
    bit_num = total_bit_num - max(bit_num1, bit_num2)

    # Assume calculate_in_out_hilbert supports a list of queries
    count = calculate_in_out_hilbert(mapped_queries, bit_num, d)

    return ceil(candidate_result / page_size) + count

# def my_worst_case_bound_hc(query, total_bit_num, query_range_length=10, page_size=100, candidate_result=0, d=2):

#     # count1 = count_move_in_out(query, query_range_length, page_size, d)

#     dim_low = query[0 : d]
#     dim_high = query[d: ]
#     x = dim_high[0] - dim_low[0]
#     y = dim_high[1] - dim_low[1]
#     cell_size = ceil(sqrt(x + y) * page_size)
#     mapped_dim_low = (ceil(dim_low[0] / cell_size), ceil(dim_low[1] / cell_size))
#     mapped_dim_high = (ceil(dim_high[0] / cell_size), ceil(dim_high[1] / cell_size))
#     mapped_query = (mapped_dim_low, mapped_dim_high)
#     bit_num1 = ceil(log(x / cell_size, 2))
#     bit_num2 = ceil(log(y / cell_size, 2))
#     # cell_bit = ceil(log(cell_size, 2))
#     bit_num = total_bit_num - max(bit_num1, bit_num2)


#     count2 = calculate_in_out_hilbert(mapped_query, bit_num, d)

#     # count = count2 if count1 == count2 else count1
#     count = count2

#     return ceil(candidate_result / page_size) + count


#################This is for Z-Curve###################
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


def calculate_in_out_zc_reference(query_range, bit_num=4, d=2, pattern_shift=[0,0]):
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


def calculate_in_out_zc(query_range, bit_num=4, d=2, pattern_shift=[0,0], *, axis_order=None):
    """Native endpoint-membership crossings; this adapter accepts inclusive cells."""
    _crossing_migration_notice("calculate_in_out_zc")
    curve = _crossing_curve("zc", bit_num, d, axis_order)
    return curve.count(*_inclusive_crossing_box(query_range, d))


def my_worst_case_bound_zc(query_list, total_bit_num, page_size=100, candidate_result=0, d=2):
    # 1. scale query to our space, 
    # need to find the mapped query start point and end point. 
    # need to give correct bit_num 
    count = 0
    for query in query_list:
        dim_low = query[0 : d]
        dim_high = query[d: ]
        x = dim_high[0] - dim_low[0]
        y = dim_high[1] - dim_low[1]
        cell_size = ceil(sqrt(x + y) * page_size)
        mapped_dim_low = (ceil(dim_low[0] / cell_size), ceil(dim_low[1] / cell_size))
        mapped_dim_high = (ceil(dim_high[0] / cell_size), ceil(dim_high[1] / cell_size))
        mapped_query = (mapped_dim_low, mapped_dim_high)
        bit_num1 = ceil(log(x / cell_size, 2))
        bit_num2 = ceil(log(y / cell_size, 2))
        bit_num = total_bit_num - max(bit_num1, bit_num2)
        count += calculate_in_out_zc(mapped_query, bit_num, 2, axis_order=(0, 1))
    return ceil(candidate_result / page_size) + count


#################This is for C-Curve###################

def calculate_in_out_lc_reference(query_range, bit_num=4, d=2, pattern_shift=[0,0]):
    query_range = [list(subtuple) for subtuple in query_range]
    dim_low = query_range[0]
    dim_high = query_range[1]
    return min(dim_high[i] - dim_low[i] + 1 for i in range(d))


def calculate_in_out_lc(query_range, bit_num=4, d=2, pattern_shift=[0,0], *, axis_order=None):
    """Native endpoint-membership crossings, not the legacy minimum-side heuristic."""
    _crossing_migration_notice("calculate_in_out_lc")
    curve = _crossing_curve("lc", bit_num, d, axis_order)
    return curve.count(*_inclusive_crossing_box(query_range, d))


def my_worst_case_bound_lc(query_list, total_bit_num, page_size=100, candidate_result=0, d=2):
    # 1. scale query to our space, 
    # need to find the mapped query start point and end point. 
    # need to give correct bit_num 
    count = 0
    for query in query_list:
        dim_low = query[0 : d]
        dim_high = query[d: ]
        x = dim_high[0] - dim_low[0]
        y = dim_high[1] - dim_low[1]
        cell_size = ceil(sqrt(x + y) * page_size)
        mapped_dim_low = (ceil(dim_low[0] / cell_size), ceil(dim_low[1] / cell_size))
        mapped_dim_high = (ceil(dim_high[0] / cell_size), ceil(dim_high[1] / cell_size))
        mapped_query = (mapped_dim_low, mapped_dim_high)
        bit_num1 = ceil(log(x / cell_size, 2))
        bit_num2 = ceil(log(y / cell_size, 2))
        bit_num = max(bit_num1, bit_num2)
        bit_num = total_bit_num - max(bit_num1, bit_num2)
        count += calculate_in_out_lc(mapped_query, bit_num, 2)
    return ceil(candidate_result / page_size) + count


def measure_sfc(sfc_type, query_list, bit_num, dim, is_rank_space, candidate_result, page_size=100, query_range_length=10):

    scale_factor = pow(2, bit_num)
    scaled_query_list = [
        [int(x * scale_factor) for x in query]
        for query in query_list
    ]

    if sfc_type == 'zc':
        return my_worst_case_bound_zc(scaled_query_list, bit_num, page_size=page_size, candidate_result=0, d=dim)
    elif sfc_type == 'lc':
        return my_worst_case_bound_lc(scaled_query_list, bit_num, page_size=page_size, candidate_result=0, d=dim)
    elif sfc_type == 'hc':
        return my_worst_case_bound_hc(scaled_query_list, bit_num, page_size=page_size, candidate_result=0, d=dim)
    else:
        raise ValueError(f"Unknown sfc type: {sfc_type}")

def measure_sfc_hudi(sfc_type, query, bit_num, dim, is_rank_space, page_size=100, m=10):

    return 1
    dim_low = query[0 : dim]
    dim_high = query[dim: ]
    x = dim_high[0] - dim_low[0]
    y = dim_high[1] - dim_low[1]
    cell_size = ceil(sqrt(x + y) * page_size)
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
