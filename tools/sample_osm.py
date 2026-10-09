
import osmium
import sys
import os
import csv
import random
import pandas as pd
import numpy as np

root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(root_dir)
from constants import *

np.random.seed(SEED)
random.seed(SEED)

def sample_data(input_file, initnal_num='1', num_samples=[1]):

    df = pd.read_csv(input_file)
    
    for num_sample in num_samples:
        num_sample = min(num_sample, len(df))
        
        sample_df = df.sample(n=num_sample)

        output_file = input_file.replace(initnal_num, str(num_sample))
        
        sample_df.to_csv(output_file, index=False, header=False)


if __name__ == '__main__':

    data_sizes = [20000000, 40000000, 60000000, 80000000]

    # sample_data('data/real/dataset/india_100000000.csv', 'data/real/dataset/india', data_sizes1)
    sample_data('/media/liuguanli/T7/Ubuntu_Datasets/sfc_bound/datasets/us_100000000_2_1.csv', '100000000', data_sizes)
