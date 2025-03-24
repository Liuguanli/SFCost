

# /media/liuguanli/T7/Ubuntu_Datasets/yellow taxi/2009/yellow_tripdata_2009-01.parquet

import pandas as pd
import os
import numpy as np

months = [f"{m:02d}" for m in range(1, 13)]

csv_files = []

for month in months:

    parquet_file = f"/media/liuguanli/T7/Ubuntu_Datasets/yellow_taxi/2009/yellow_tripdata_2009-{month}.parquet"
    if not os.path.exists(parquet_file):
        continue
    csv_file = f"/media/liuguanli/T7/Ubuntu_Datasets/yellow_taxi/2009/yellow_tripdata_2009-{month}.csv"
    csv_files.append(csv_file)
    if os.path.exists(csv_file) and os.path.getsize(csv_file) > 0:
        continue
    df = pd.read_parquet(parquet_file)
    df.to_csv(csv_file, index=False)


def clean_data(df):

    # 将日期时间字段转换为 pandas datetime
    df.loc[:, 'Trip_Pickup_DateTime'] = pd.to_datetime(df['Trip_Pickup_DateTime'])
    df.loc[:, 'Trip_Dropoff_DateTime'] = pd.to_datetime(df['Trip_Dropoff_DateTime'])

    # 按经纬度范围过滤记录，并调用 .copy() 生成副本
    df = df.loc[
        (df['Start_Lon'] >= -180) & (df['Start_Lon'] <= 180) &
        (df['Start_Lat'] >= -90)  & (df['Start_Lat'] <= 90) &
        (df['End_Lon']   >= -180) & (df['End_Lon']   <= 180) &
        (df['End_Lat']   >= -90)  & (df['End_Lat']   <= 90)
    ]

    try:
        # 将 Passenger_Count 转为数字类型，填充空值为 -1
        int_cols = ['Passenger_Count']
        for col in int_cols:
            df.loc[:, col] = pd.to_numeric(df[col], errors='coerce').fillna(-1).astype(int)
    except Exception as e:
        print("Skipped column:", e)

    # 对指定列填充空值为 0
    cols = ['Trip_Distance', 'Fare_Amt', 'Total_Amt', 'Passenger_Count', 'Tip_Amt', 'surcharge', 'Tolls_Amt']
    df.loc[:, cols] = df[cols].fillna(0)

    # 过滤掉不满足条件的记录，并生成副本
    df = df.loc[
        (df['Trip_Distance'] > 0) & 
        (df['Fare_Amt'] >= 0) & 
        (df['Total_Amt'] > 0) & 
        (df['Passenger_Count'] > 0) & 
        (df['Tip_Amt'] >= 0) & 
        (df['surcharge'] >= 0) & 
        (df['Tolls_Amt'] >= 0)
    ]

    # 删除重复行
    df = df.drop_duplicates()

    # 删除上下车时间相同的行，并生成副本
    df = df.loc[df['Trip_Pickup_DateTime'] != df['Trip_Dropoff_DateTime']]

    # 只保留指定列
    df = df[
        [
            'Trip_Pickup_DateTime',
            'Trip_Dropoff_DateTime',
            'Start_Lon',
            'Start_Lat',
            'End_Lon',
            'End_Lat',
            'Total_Amt',
            'Passenger_Count',
            'Trip_Distance'
        ]
    ]

    return df


# Read and concatenate all CSVs
# merged_df = pd.concat((pd.read_csv(f) for f in csv_files), ignore_index=True)
# merged_df.to_csv('/media/liuguanli/T7/Ubuntu_Datasets/yellow taxi/2009/NYC_2009_merged.csv', index=False)


# merged_df = pd.read_csv('/media/liuguanli/T7/Ubuntu_Datasets/yellow taxi/2009/NYC_2009_merged.csv')

# # Save the merged DataFrame to a new CSV file
# merged_df = clean_data(merged_df)
# merged_df.to_csv('/media/liuguanli/T7/Ubuntu_Datasets/yellow taxi/2009/NYC_2009_cleaned.csv', index=False)



chunk_size = 500_000  # Adjust based on available memory
csv_path = "/media/liuguanli/T7/Ubuntu_Datasets/yellow_taxi/2009/NYC_2009_merged.csv"
cleaned_csv_path = "/media/liuguanli/T7/Ubuntu_Datasets/yellow_taxi/2009/NYC_2009_cleaned.csv"

with pd.read_csv(csv_path, chunksize=chunk_size) as reader:
    for i, chunk in enumerate(reader):
        print(f"Processing chunk {i+1}")
        chunk = clean_data(chunk)  # Apply cleaning function
        chunk.to_csv(cleaned_csv_path, mode='a', header=(i == 0), index=False)  # Append mode