

# /media/liuguanli/T7/Ubuntu_Datasets/yellow taxi/2015/yellow_tripdata_2015-01.parquet

import pandas as pd
import os
import numpy as np

months = [f"{m:02d}" for m in range(1, 13)]

csv_files = []

for month in months:

    parquet_file = f"/media/liuguanli/T7/Ubuntu_Datasets/yellow taxi/2015/yellow_tripdata_2015-{month}.parquet"
    if not os.path.exists(parquet_file):
        continue
    csv_file = f"/media/liuguanli/T7/Ubuntu_Datasets/yellow taxi/2015/yellow_tripdata_2015-{month}.csv"
    csv_files.append(csv_file)
    if os.path.exists(csv_file) and os.path.getsize(csv_file) > 0:
        continue
    df = pd.read_parquet(parquet_file)
    df.to_csv(csv_file, index=False)


# data cleaning
def clean_data(df):
    df['VendorID'] = df['VendorID'].astype(str)

    # Convert tpep_pickup_datetime and tpep_dropoff_datetime to pandas datetime.
    df['tpep_pickup_datetime'] = pd.to_datetime(df['tpep_pickup_datetime'])
    df['tpep_dropoff_datetime'] = pd.to_datetime(df['tpep_dropoff_datetime'])

    # drop every store_and_fwd_flag value different from 'N' or 'Y' or 'n' or 'y' or 'no' or 'yes' or 'ye' or 'ys'
    valid_flags = ['N', 'Y', 'n', 'y', 'no', 'yes', 'ye', 'ys']
    df = df[df['store_and_fwd_flag'].isin(valid_flags)]
    df['store_and_fwd_flag'] = df['store_and_fwd_flag'].map({'N': 0, 'Y': 1,'n': 0,'y':1,'no': 0,'yes':1,'ye':1,'ys':1})
    
    try:

        # Make RatecodeID, PULocationID, DOLocationID, passenger_count, payment_type as int type
        int_cols = ['store_and_fwd_flag','RatecodeID', 'PULocationID', 'DOLocationID', 'passenger_count', 'payment_type']
        # int_cols = ['store_and_fwd_flag','RatecodeID', 'PULocationID', 'DOLocationID', 'passenger_count', 'payment_type', 'trip_type']
        for col in int_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(-1).astype(int)

    except:
        print("Skiped column")

    # Drop negative or zero values of trip_distance, fare_amount, total_amount
    df = df[(df['trip_distance'] > 0) & (df['fare_amount'] > 0) & (df['total_amount'] > 0) & (df['passenger_count'] > 0) & (df['tip_amount'] > 0)]

    cols = ['congestion_surcharge', 'improvement_surcharge', 'tolls_amount', 'tip_amount', 'extra', 'mta_tax', 'airport_fee']
    df[cols] = df[cols].fillna(0)

    # Drop negative values of congestion_surcharge, improvement_surcharge, tolls_amount, tip_amount, extra, mta_tax
    df = df[(df['congestion_surcharge'] >= 0) & (df['improvement_surcharge'] >= 0) & (df['tolls_amount'] >= 0) &
            (df['tip_amount'] >= 0) & (df['extra'] >= 0) & (df['mta_tax'] >= 0) & (df['airport_fee'] >= 0)]

    # Drop duplicated rows
    df = df.drop_duplicates()

    # Drop rows with same pickup and dropoff time
    df = df[df['tpep_pickup_datetime'] != df['tpep_dropoff_datetime']]
    
    return df


# Read and concatenate all CSVs
merged_df = pd.concat((pd.read_csv(f) for f in csv_files), ignore_index=True)
merged_df.to_csv('/media/liuguanli/T7/Ubuntu_Datasets/yellow taxi/2015/NYC_2015_merged.csv', index=False)

# Save the merged DataFrame to a new CSV file
merged_df = clean_data(merged_df)
merged_df.to_csv('/media/liuguanli/T7/Ubuntu_Datasets/yellow taxi/2015/NYC_2015_cleaned.csv', index=False)
