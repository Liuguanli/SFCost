
# list all datasets we have
# add class tag for the dataset
# only keep important columns


import gzip
import json
import pandas as pd
import os

output_file = "/media/liuguanli/T7/Ubuntu_Datasets/amazon_review/2023/amazon_review_all.csv"

# 需要提取的列
columns_to_extract = ["rating", "asin", "parent_asin", "user_id", "timestamp", "helpful_vote", "verified_purchase"]  # 你需要的列



category_list = ["All_Beauty", "Amazon_Fashion", "Appliances", "Arts_Crafts_and_Sewing", "Automotive", 
                 "Baby_Products", "Beauty_and_Personal_Care",
                "CDs_and_Vinyl", "Digital_Music", "Gift_Cards",
                "Grocery_and_Gourmet_Food", "Handmade_Products", "Health_and_Household", "Health_and_Personal_Care"
                "Industrial_and_Scientific", "Magazine_Subscriptions",
                "Software", "Sports_and_Outdoors", "Subscription_Boxes",
                "Tools_and_Home_Improvement", "Toys_and_Games", "Video_Games"]

category_list_others = ["Books", "Cell_Phones_and_Accessories", "Clothing_Shoes_and_Jewelry", "Electronics",
                        "Home_and_Kitchen","Kindle_Store", "Movies_and_TV", "Musical_Instruments", "Office_Products", 
                        "Patio_Lawn_and_Garden", "Pet_Supplies", "Unknown"]


name_pattern = "/media/liuguanli/T7/Ubuntu_Datasets/amazon_review/2023/{name}.jsonl.gz"

file_exists = False 

for category in category_list:
    file_path = name_pattern.format(name=category)
    print(file_path)
    if os.path.exists(file_path):
                
        data = []
        with open(file_path, "rt", encoding="utf-8") as f:
            for line in f:
                record = json.loads(line) 
                selected_data = {col: record.get(col, None) for col in columns_to_extract} 
                selected_data["category"] = category  
                data.append(selected_data)

        df = pd.DataFrame(data)

        df_clean = df.dropna()

        df.rename(columns={"timestamp": "record_timestamp"}, inplace=True)
        df["record_timestamp"] = pd.to_datetime(df["record_timestamp"], unit="ms")

        df.to_csv(output_file, mode="a", index=False, encoding="utf-8", header=not file_exists)

        file_exists = True

print(f"CSV file saved: {output_file}")



