import itertools
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.gridspec as gridspec
import time
from math import sqrt, ceil
import math
import json
from collections import defaultdict

# Define a function to calculate Z-order (Morton code) for 2D points
import numpy as np
import pandas as pd
np.random.seed(42)

plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42

# def z_order(x, y):
#     # Interleave the bits of x and y to form the Z-order value
#     z_value = 0
#     for i in range(max(x.bit_length(), y.bit_length())):
#         z_value |= ((x >> i) & 1) << (2 * i + 1) | ((y >> i) & 1) << (2 * i)
#     return z_value
def z_order(*coords):
    """Calculate Z-order (Morton code) for a point with d dimensions."""
    z_value = 0
    # Convert to Python int to use bit_length
    max_bits = max(int(coord).bit_length() for coord in coords)
    
    for i in range(max_bits):
        for j, coord in enumerate(coords):
            # Ensure coord is a Python int before bit manipulation
            z_value |= ((int(coord) >> i) & 1) << (i * len(coords) + j)
    
    return z_value

# def order_points(points_ranked):

#     # Calculate the Z-order values for each ranked point
#     z_values = [z_order(int(x), int(y)) for x, y in points_ranked]
    
#     # Combine points with their Z-order values and sort by Z-order
#     points_with_z = list(zip(points_ranked, z_values))
#     points_sorted_by_z = sorted(points_with_z, key=lambda item: item[1])

#     return points_sorted_by_z

def order_points(points_ranked):
    """
    Calculate Z-order values for each point in d dimensions and sort points based on Z-order.
    
    Parameters:
    points_ranked (ndarray): Array of points with ranked coordinates in d dimensions.

    Returns:
    List of tuples with points and their Z-order values, sorted by Z-order.
    """
    # Calculate the Z-order values for each ranked point in d dimensions
    z_values = [z_order(*point) for point in points_ranked]
    
    # Combine points with their Z-order values and sort by Z-order
    points_with_z = list(zip(points_ranked, z_values))
    points_sorted_by_z = sorted(points_with_z, key=lambda item: item[1])

    return points_sorted_by_z


def get_blocks(B, points_ranked):

    points_sorted_by_z = order_points(points_ranked)
    blocks = [points_sorted_by_z[i:i + B] for i in range(0, len(points_sorted_by_z), B)]
    
    return blocks

# def rectangles_intersect(rect1, rect2):
#     # rect1 and rect2 are defined as [(x_min, y_min), (x_max, y_max)]
#     (x1_min, y1_min), (x1_max, y1_max) = rect1
#     (x2_min, y2_min), (x2_max, y2_max) = rect2
#     return not (x1_max < x2_min or x1_min > x2_max or y1_max < y2_min or y1_min > y2_max)

def rectangles_intersect(rect1, rect2):
    """
    Check if two hyperrectangles in d dimensions intersect.

    Parameters:
    rect1, rect2: Each is defined as [(min_1, min_2, ..., min_d), (max_1, max_2, ..., max_d)]
                  where min_i and max_i are the minimum and maximum bounds in the i-th dimension.

    Returns:
    bool: True if the rectangles intersect, False otherwise.
    """
    for dim in range(len(rect1[0])):  # Iterate over each dimension
        min1, max1 = rect1[0][dim], rect1[1][dim]
        min2, max2 = rect2[0][dim], rect2[1][dim]
        if max1 < min2 or min1 > max2:
            return False  # No overlap in this dimension
    
    return True  # Overlap in all dimensions

def gen_points(n=100, d=2):
    space_dim = n
    # Step 1: Generate n random points with integer coordinates in the n^d space
    points_int = np.random.randint(0, space_dim, size=(n, d))
    
    # Step 2: Convert points to a DataFrame for easier manipulation
    col_names = [f'dim_{i}' for i in range(d)]
    df_points = pd.DataFrame(points_int, columns=col_names)
    
    # Step 3: Sort and assign unique ranks for each dimension
    for dim in col_names:
        df_points[f'{dim}_rank'] = df_points[dim].rank(method='first').astype(int) - 1
    
    # Ensure unique ranks by sorting and assigning integers directly for each dimension
    for dim in col_names:
        df_points = df_points.sort_values(by=dim).reset_index(drop=True)
        df_points[f'{dim}_rank'] = range(n)
    
    # Create new points with the ranked coordinates
    ranked_columns = [f'{dim}_rank' for dim in col_names]
    points_ranked = df_points[ranked_columns].to_numpy()

    return points_ranked

def count_points_in_hypercuboid(points, query_hypercuboid):
    """
    Counts the number of points within a given hypercuboid in d dimensions.

    Parameters:
    points (ndarray): Array of points with ranked coordinates in d dimensions.
    query_hypercuboid (tuple of tuples): The hypercuboid bounds defined as ((min_1, ..., min_d), (max_1, ..., max_d)).

    Returns:
    int: The number of points inside the hypercuboid.
    """
    min_bounds, max_bounds = query_hypercuboid  # Unpack hypercuboid bounds

    # Count points within the hypercuboid by checking bounds in each dimension
    points_in_hypercuboid = [
        point for point in points
        if all(min_bounds[dim] <= point[dim] <= max_bounds[dim] for dim in range(len(min_bounds)))
    ]
    return len(points_in_hypercuboid)

def count_points_in_rect(points, query_rect):
    """
    Counts the number of points within a given rectangle.

    Parameters:
    points (list of tuples): A list of (x, y) points.
    query_rect (tuple of tuples): The rectangle bounds defined as ((x_min, y_min), (x_max, y_max)).

    Returns:
    int: The number of points inside the rectangle.
    """
    (x_min, y_min), (x_max, y_max) = query_rect  # Unpack rectangle bounds

    # Count points within the rectangle
    points_in_rect = [
        point for point in points if x_min <= point[0] <= x_max and y_min <= point[1] <= y_max
    ]
    return len(points_in_rect)


def rectangles_intersect_d(rect1, rect2):
    """Check if two hyperrectangles intersect in d dimensions."""
    return all(rect1[1][dim] >= rect2[0][dim] and rect1[0][dim] <= rect2[1][dim] for dim in range(len(rect1[0])))


def plot(points_ranked, space_dim=100, query_range_len=10, aspect_ratio=1, step=3, B=4, image_name="image.png"):
    start_time = time.time()
    # points_ranked = gen_points(space_dim)
    elapsed_time = time.time() - start_time
    print(f"Data generated: {elapsed_time:.2f} seconds")
    start_time = time.time()
    blocks = get_blocks(B, points_ranked)
    elapsed_time = time.time() - start_time
    print(f"Blocks generated: {elapsed_time:.2f} seconds")
    m = query_range_len
    m1 = query_range_len
    m2 = query_range_len * aspect_ratio
    
    # Reusing previous data from ranked points and blocks
    
    # Create a figure with a main plot and two marginal histograms
    fig = plt.figure(figsize=(8, 8))
    gs = gridspec.GridSpec(2, 2, width_ratios=[5, 1], height_ratios=[1, 5], wspace=0.05, hspace=0.05)
    
    # Main scatter plot
    ax_main = fig.add_subplot(gs[1, 0])
    ax_main.scatter(points_ranked[:, 0], points_ranked[:, 1], s=5, alpha=0.7, color='green', label="Ranked Points")
    # ax_main.set_title(f"Ranked Points with {m}x{m} Rectangles, Step Size {step}")
    # ax_main.set_xlabel('X Coordinate')
    # ax_main.set_ylabel('Y Coordinate')

    ax_main.set_xticks([0, int(space_dim / 4), int(space_dim / 2), int(space_dim * 3 / 4), space_dim])
    ax_main.set_yticks([0, int(space_dim / 4), int(space_dim / 2), int(space_dim * 3 / 4), space_dim])

    start_time = time.time()
    # Store intersection counts for each generated rectangle
    intersection_counts = {}

    worst_case_bounds = {}
    # Draw rectangles in the space from x=0 to x=n, y=0 to y=n with specified step size
    for x in range(1, space_dim - m1 + 1, step):
        for y in range(1, space_dim - m2 + 1, step):
            # Draw a rectangle at each (x, y) position with dimensions m * m
            rect = patches.Rectangle((x, y), m1, m2, linewidth=0.1, edgecolor='blue', facecolor='none')
            ax_main.add_patch(rect)
            query_rect = [(x, y), (x + m1, y + m2)]
            count = 0
            for block in blocks:
                block_points = np.array([point[0] for point in block])
                min_x, min_y = block_points[:, 0].min(), block_points[:, 1].min()
                max_x, max_y = block_points[:, 0].max(), block_points[:, 1].max()
                block_rect = [(min_x, min_y), (max_x, max_y)]
                # Check if the query rectangle intersects with the block's MBR
                if rectangles_intersect(query_rect, block_rect):
                    count += 1
    
            intersection_counts[tuple(query_rect)] = count
            
            k = count_points_in_rect(points_ranked, query_rect)

            # print(k, count)

            worst_case_bounds[tuple(query_rect)] = math.ceil(k / B) + 3 * math.ceil(sqrt(m1 + m2) / sqrt(B)) + 2 # 2 = d, 3 = d + 1

    elapsed_time = time.time() - start_time
    print(f"Counts calculated: {elapsed_time:.2f} seconds")

    start_time = time.time()
    # Plot MBRs for each block
    for block in blocks:
        # Extract the points in the block
        block_points = np.array([point[0] for point in block])
    
        # Calculate MBR: min and max bounds for x and y in this block
        min_x, min_y = block_points[:, 0].min(), block_points[:, 1].min()
        max_x, max_y = block_points[:, 0].max(), block_points[:, 1].max()
    
        # Draw the MBR rectangle
        rect = patches.Rectangle((min_x, min_y), max_x - min_x, max_y - min_y, linewidth=0.5, edgecolor='red', facecolor='none')
        ax_main.add_patch(rect)
    
    # Prepare the data for the counts
    # x_vals = [x for ((x, y), (x_m, y_m)), count in intersection_counts.items()]
    # y_vals = [y for ((x, y), (x_m, y_m)), count in intersection_counts.items()]
    # counts = [count for _, count in intersection_counts.items()]

    from collections import defaultdict

    # Initialize dictionaries to accumulate counts for the same x and y values
    x_accumulated_counts = defaultdict(int)
    y_accumulated_counts = defaultdict(int)
    
    # Loop through intersection_counts to accumulate the counts for the same x and y values
    for ((x, y), (x_m, y_m)), count in intersection_counts.items():
        x_accumulated_counts[x] += count
        y_accumulated_counts[y] += count

    worst_x_accumulated_counts = defaultdict(int)
    worst_y_accumulated_counts = defaultdict(int)
    
    for ((x, y), (x_m, y_m)), count in worst_case_bounds.items():
        worst_x_accumulated_counts[x] += count
        worst_y_accumulated_counts[y] += count
    
    # Prepare lists of x and y values and their corresponding accumulated counts
    x_vals = list(x_accumulated_counts.keys())
    x_counts = list(x_accumulated_counts.values())

    worst_x_vals = list(worst_x_accumulated_counts.keys())
    worst_x_counts = list(worst_x_accumulated_counts.values())

    # Find the maximum and minimum x_counts and the corresponding x_vals
    valid_x_counts = x_counts[0:space_dim-m1]
    # valid_worst_x_counts = worst_x_counts[0:space_dim-m]

    max_x_count = max(valid_x_counts)
    max_worst_x_count = max(worst_x_counts)
    min_x_count = min(valid_x_counts)
    
    # Find the corresponding x_values for the max and min counts
    max_x_value = x_vals[valid_x_counts.index(max_x_count)]
    min_x_value = x_vals[valid_x_counts.index(min_x_count)]
    
    # Print the results
    print(f"Maximum x_count: {max_x_count}, Corresponding x_value: {max_x_value}")
    print(f"Minimum x_count: {min_x_count}, Corresponding x_value: {min_x_value}")
    
    y_vals = list(y_accumulated_counts.keys())
    y_counts = list(y_accumulated_counts.values())

    worst_y_vals = list(worst_y_accumulated_counts.keys())
    worst_y_counts = list(worst_y_accumulated_counts.values())

    valid_y_counts = y_counts[0:space_dim-m2]
    
    max_y_count = max(valid_y_counts)
    max_worst_y_count = max(worst_y_counts)
    min_y_count = min(valid_y_counts)

    max_y_value = x_vals[valid_y_counts.index(max_y_count)]
    min_y_value = x_vals[valid_y_counts.index(min_y_count)]
    
    # Print the results
    print(f"Maximum y_count: {max_y_count}, Corresponding y_value: {max_y_value}")
    print(f"Minimum y_count: {min_y_count}, Corresponding y_value: {min_y_value}")

    # # Marginal bar plot for X axis, using a bar plot based on the counts
    # ax_histx = fig.add_subplot(gs[0, 0], sharex=ax_main)
    # ax_histx.bar(x_vals, x_counts, color='gray', edgecolor='gray', width=0.9)
    # ax_histx.plot(x_vals, x_counts, color='purple') 
    # ax_histx.axis('off')  # Turn off the axis for a cleaner look
    
    # # Marginal bar plot for Y axis, using a bar plot based on the counts
    # ax_histy = fig.add_subplot(gs[1, 1], sharey=ax_main)
    # ax_histy.barh(y_vals, y_counts, color='gray', edgecolor='gray', height=0.9)
    # ax_histy.plot(y_counts, y_vals, color='purple') 
    # ax_histy.axis('off')  # Turn off the axis for a cleaner look

    # Marginal bar plot for X axis, using a bar plot based on the counts
    ax_histx = fig.add_subplot(gs[0, 0], sharex=ax_main)
    ax_histx.bar(x_vals, x_counts, color='gray', edgecolor='gray', width=0.9)
    ax_histx.plot(x_vals, x_counts, color='purple') 
    ax_histx.plot(worst_x_vals, worst_x_counts, color='black') 
    
    # Turn on the y-axis and add y-axis label
    ax_histx.set_ylabel("Count")  # Label for clarity
    ax_histx.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)  # Turn off x-axis
    ax_histx.yaxis.tick_left()  # Position ticks to the left side
    ax_histx.set_yticks([min_x_count, max_x_count, max_worst_x_count])

    # ax_histx.plot(max_x_value, max_x_count, marker='*', color='red', markersize=4, label="Max Point")
    # ax_histx.plot(min_x_value, min_x_count, marker='*', color='blue', markersize=4, label="Min Point")
    # Annotate the maximum point
    # ax_histx.text(
    #     max_x_value, max_x_count, f'({max_x_value}, {max_x_count})',
    #     color='red', ha='left', va='center', fontsize=8
    # )
    
    # # Annotate the minimum point
    # ax_histx.text(
    #     min_x_value, min_x_count, f'({min_x_value}, {min_x_count})',
    #     color='blue', ha='left', va='center', fontsize=8
    # )
    ax_histx.spines['top'].set_visible(False)
    ax_histx.spines['right'].set_visible(False)
    # ax_histx.spines['left'].set_visible(False)
    # ax_histx.spines['bottom'].set_visible(False)
    
    # Marginal bar plot for Y axis, using a bar plot based on the counts
    ax_histy = fig.add_subplot(gs[1, 1], sharey=ax_main)
    ax_histy.barh(y_vals, y_counts, color='gray', edgecolor='gray', height=0.9)
    ax_histy.plot(y_counts, y_vals, color='purple') 
    ax_histy.plot(worst_y_counts, worst_y_vals, color='black') 
    
    # Enable only the x-axis on ax_histy and remove the y-axis
    ax_histy.set_xlabel("Count")  # Add x-axis label for clarity
    ax_histy.tick_params(axis='y', which='both', left=False, right=False, labelleft=False)  # Turn off y-axis ticks and labels
    ax_histy.xaxis.tick_bottom()  # Position ticks at the bottom for the x-axis
    ax_histy.set_xticks([min_y_count, max_y_count, max_worst_y_count])
    # Rotate the x-tick labels by 90 degrees clockwise
    ax_histy.set_xticklabels([min_y_count, max_y_count, max_worst_y_count], rotation=270)

    # ax_histy.plot(max_y_count, max_y_value, marker='*', color='red', markersize=4, label="Max Point")
    # ax_histy.plot(min_y_count, min_y_value, marker='*', color='blue', markersize=4, label="Min Point")

    # Annotate the maximum point
    # ax_histy.text(
    #     max_y_count, max_y_value, f'({max_y_count}, {max_y_value})',
    #     color='red', ha='left', va='center', fontsize=8
    # )
    
    # # Annotate the minimum point
    # ax_histy.text(
    #     min_y_count, min_y_value, f'({min_y_count}, {min_y_value})',
    #     color='blue', ha='left', va='center', fontsize=8
    # )
    # Remove borders (spines) for a cleaner look
    ax_histy.spines['top'].set_visible(False)
    ax_histy.spines['right'].set_visible(False)
    # ax_histy.spines['left'].set_visible(False)
    # ax_histy.spines['bottom'].set_visible(False)

    elapsed_time = time.time() - start_time
    print(f"Histograms calculated: {elapsed_time:.2f} seconds")

    # Final plot settings
    # ax_main.set_xlim(0, space_dim)
    # ax_main.set_ylim(0, space_dim)

    if image_name:
        plt.savefig("images/demo_worst_case/" + image_name + ".png", format='png', bbox_inches='tight')
        plt.savefig("images/demo_worst_case/" + image_name + ".pdf", format='pdf', bbox_inches='tight')
    
    # Show the plot
    start_time = time.time()
    # plt.show()
    elapsed_time = time.time() - start_time
    print(f"plt.show(): {elapsed_time:.2f} seconds")
    plt.close(fig)


def count_intersections_and_bounds(points_ranked, blocks, space_dim, m, step, B, d):
    intersection_counts = {}
    worst_case_bounds = {}

    # Generate d-dimensional ranges dynamically
    ranges = [range(1, space_dim - m + 1, step)] * len(points_ranked[0])

    # Define hypercuboid dimensions in d dimensions
    for query_coords in np.array(np.meshgrid(*ranges)).T.reshape(-1, len(points_ranked[0])):
        # Define a d-dimensional query hypercuboid with dimensions m in each dimension
        query_hypercuboid = (query_coords, query_coords + m)
        count = 0

        # Check for intersection with each block's MBR
        for block in blocks:
            block_points = np.array([point[0] for point in block])

            # Calculate the min and max bounds for each dimension in the block
            min_bounds = block_points.min(axis=0)
            max_bounds = block_points.max(axis=0)
            block_hypercuboid = (min_bounds, max_bounds)

            # Check if the query hypercuboid intersects with the block's MBR
            if rectangles_intersect_d(query_hypercuboid, block_hypercuboid):
                count += 1

        # Store the intersection count for this hypercuboid
        intersection_counts[tuple(map(tuple, query_hypercuboid))] = count

        # Count points within the d-dimensional hypercuboid
        k = count_points_in_hypercuboid(points_ranked, query_hypercuboid)

        # Optional: Calculate worst-case bounds (example for d dimensions)
        worst_case_bounds[tuple(map(tuple, query_hypercuboid))] = ceil(k / B) + d * ceil((d * m ** (d - 1)) ** (1.0 / d) / B ** (1- 1.0 / d)) + d

    return intersection_counts, worst_case_bounds

def report_bounds(intersection_counts, worst_case_bounds, d, output_filename):
    # Initialize dictionaries to accumulate counts for each dimension
    accumulated_counts = [defaultdict(int) for _ in range(d)]
    worst_accumulated_counts = [defaultdict(int) for _ in range(d)]
    
    # Loop through intersection_counts to accumulate counts for each dimension
    for (min_bounds, max_bounds), count in intersection_counts.items():
        for dim in range(d):
            accumulated_counts[dim][min_bounds[dim]] += count
    
    # Accumulate worst-case bounds for each dimension
    for (min_bounds, max_bounds), count in worst_case_bounds.items():
        for dim in range(d):
            worst_accumulated_counts[dim][min_bounds[dim]] += count
    
    # Prepare lists of values and counts for each dimension
    values = [list(accumulated_counts[dim].keys()) for dim in range(d)]
    counts = [list(accumulated_counts[dim].values()) for dim in range(d)]
    worst_values = [list(worst_accumulated_counts[dim].keys()) for dim in range(d)]
    worst_counts = [list(worst_accumulated_counts[dim].values()) for dim in range(d)]
    
    # Calculate maximum and minimum counts for each dimension
    max_counts = [max(count) for count in counts]
    min_counts = [min(count) for count in counts]
    max_worst_counts = [max(worst_count) for worst_count in worst_counts]
    
    # Prepare data to be saved to JSON
    report_data = {}
    for dim in range(d):
        report_data[f"Dimension {dim+1}"] = {
            "Minimum count": min_counts[dim],
            "Maximum count": max_counts[dim],
            "Maximum worst-case count": max_worst_counts[dim]
        }
    
    # Write data to JSON file
    with open(output_filename, "w") as json_file:
        json.dump(report_data, json_file, indent=4)

    print(f"Report saved to {output_filename}")


def draw_demo_images():
    pattern = "n_{space_dim}_query_size_{query_range_len}_step_{step}_B_{B}_aspect_ratio_{aspect_ratio}"

    space_dims = [1024]
    # query_range_lens = [32, 64, 128]
    query_range_lens = [64, 128]
    steps = [4]
    Bs = [4, 8, 16]
    aspect_ratios = [1, 4, 16]

    combinations = list(itertools.product(query_range_lens, steps, Bs, aspect_ratios))

    for space_dim in space_dims:
        points_ranked = gen_points(space_dim)
        for combination in combinations:
            query_range_len, step, B, aspect_ratio = combination
            if aspect_ratio * query_range_len >= space_dim:
                continue
            image_name = pattern.format(space_dim=space_dim, query_range_len=query_range_len, step=step, B=B, aspect_ratio=aspect_ratio)
            plot(points_ranked, space_dim=space_dim, query_range_len=query_range_len, aspect_ratio=aspect_ratio, step=step, B=B, image_name=image_name)


def gen_comparison_data():

    output_filename_pattern = "json/n_{space_dim}_query_size_{m}_step_{step}_B_{B}_d_{d}"

    space_dims = [1024]
    query_range_lens = [16, 32, 64]
    step = 16
    Bs = [4, 8, 16]
    ds = [2, 3]
    # ds = [ 4]
    for space_dim in space_dims:
        for d in ds:
            points_ranked = gen_points(space_dim, d)
            for B in Bs:
                blocks = get_blocks(B, points_ranked)
                for m in query_range_lens:           
                    start_time = time.time()     
                    intersection_counts, worst_case_bounds = count_intersections_and_bounds(points_ranked, blocks, space_dim, m, step, B, d)
                    output_filename = output_filename_pattern.format(space_dim=space_dim, m=m, step=step, B=B, d=d)
                    report_bounds(intersection_counts, worst_case_bounds, d, output_filename)
                    elapsed_time = time.time() - start_time
                    print(f"{output_filename} Time cost: {elapsed_time:.2f} seconds")    


# gen_comparison_data()
draw_demo_images()