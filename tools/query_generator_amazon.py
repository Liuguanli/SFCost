# # https://amazon-reviews-2023.github.io/

import pandas as pd
import random
import argparse


def generate_queries(args):
    # Load Amazon Review dataset
    df = pd.read_csv(args.data_file_name)

    # Ensure record_timestamp is in datetime format
    df["record_timestamp"] = pd.to_datetime(df["record_timestamp"], errors="coerce")

    # Get dataset boundaries for record_timestamp filtering
    dataset_start_date = df["record_timestamp"].min()
    dataset_end_date = df["record_timestamp"].max()

    print(f"Dataset Date Range: {df['record_timestamp'].min()} to {df['record_timestamp'].max()}")
    # max_date_range = 180  # Max query range in days

    # Calculate actual available range
    actual_date_range = (dataset_end_date - dataset_start_date).days

    max_date_range = int(args.query_range[0] * actual_date_range)

    # max_date_range = min(180, expected_range)  # Ensure max_date_range is not greater than available range

    print(f"Dataset range: {dataset_start_date} to {dataset_end_date}, available days: {actual_date_range}, using max range: {max_date_range}")

    # Select unique values for query generation
    unique_users = df["user_id"].dropna().unique().tolist()
    unique_asins = df["asin"].dropna().unique().tolist()
    unique_categories = df["category"].dropna().unique().tolist()

    unique_users.sort()  # Sort user IDs lexicographically
    total_users = len(unique_users)
    user_range = int(args.query_range[1] * total_users)
    user_id_end = total_users - user_range

    # List to store generated queries
    query_templates = []

    # Define 10 query types (each will generate 2 queries)
    query_types = [
        "Q1: Active User Analysis - Reviews Submitted",
        "Q2: Active User Analysis - Review Trends",
        "Q3: Fake Review Detection - Extreme Ratings",
        "Q4: Fake Review Detection - Verified Purchase Ratio",
        "Q5: Purchase Interest - Category Reviews",
        "Q6: Purchase Interest - Category Change",
        "Q7: Review Quality - Short Reviews",
        "Q8: Review Quality - Review Length",
        "Q9: Influential Users - Helpful Votes",
        "Q10: Influential Users - Most Product Reviews"
    ]
    query_num = args.n_queries // len(query_types)
    # Generate queries
    for query_type in query_types:
        for _ in range(query_num):  # Generate two queries per template
            # Select random `user_id`, `asin`, `category`
            random_user_start_idx = random.randint(0, user_id_end - 1)
            random_user_end_idx = random_user_start_idx + user_range
            random_user_start = unique_users[random_user_start_idx]
            random_user_end = unique_users[random_user_end_idx]
            random_asin = random.choice(unique_asins)
            random_category = random.choice(unique_categories)

            # Select a random date range from the dataset
            start_date = dataset_start_date + pd.Timedelta(days=random.randint(0, (dataset_end_date - dataset_start_date).days - max_date_range))
            end_date = start_date + pd.Timedelta(days=random.randint(1, max_date_range))

            # Generate query templates based on type
            if "Reviews Submitted" in query_type:
                query = f"""
                -- {query_type}
                SELECT user_id, COUNT(*) AS num_reviews
                FROM amazon_reviews
                WHERE record_timestamp BETWEEN '{start_date.date()}' AND '{end_date.date()}'
                AND user_id BETWEEN '{random_user_start}' AND '{random_user_end}'
                GROUP BY user_id
                ORDER BY num_reviews DESC
                LIMIT 10;
                """

            elif "Review Trends" in query_type:
                query = f"""
                -- {query_type}
                SELECT user_id, DATE_TRUNC('month', record_timestamp) AS review_month, COUNT(*) AS num_reviews
                FROM amazon_reviews
                WHERE record_timestamp BETWEEN '{start_date.date()}' AND '{end_date.date()}'
                AND user_id BETWEEN '{random_user_start}' AND '{random_user_end}'
                GROUP BY user_id, review_month
                ORDER BY user_id, review_month;
                """

            elif "Extreme Ratings" in query_type:
                query = f"""
                -- {query_type}
                SELECT user_id, 
                    SUM(CASE WHEN rating = 1 THEN 1 ELSE 0 END) AS one_star_reviews,
                    SUM(CASE WHEN rating = 5 THEN 1 ELSE 0 END) AS five_star_reviews
                FROM amazon_reviews
                WHERE record_timestamp BETWEEN '{start_date.date()}' AND '{end_date.date()}'
                AND user_id BETWEEN '{random_user_start}' AND '{random_user_end}'
                GROUP BY user_id
                ORDER BY (one_star_reviews + five_star_reviews) DESC
                LIMIT 10;
                """

            elif "Verified Purchase Ratio" in query_type:
                query = f"""
                -- {query_type}
                SELECT user_id, 
                    COUNT(*) AS total_reviews,
                    SUM(CASE WHEN verified_purchase = 'Y' THEN 1 ELSE 0 END) AS verified_reviews,
                    (SUM(CASE WHEN verified_purchase = 'Y' THEN 1 ELSE 0 END) * 1.0 / COUNT(*)) AS verified_ratio
                FROM amazon_reviews
                WHERE record_timestamp BETWEEN '{start_date.date()}' AND '{end_date.date()}'
                AND user_id BETWEEN '{random_user_start}' AND '{random_user_end}'
                GROUP BY user_id
                ORDER BY verified_ratio DESC
                LIMIT 10;
                """

            elif "Category Reviews" in query_type:
                query = f"""
                -- {query_type}
                SELECT user_id, category, COUNT(*) AS review_count
                FROM amazon_reviews
                WHERE record_timestamp BETWEEN '{start_date.date()}' AND '{end_date.date()}'
                AND user_id BETWEEN '{random_user_start}' AND '{random_user_end}'
                GROUP BY user_id, category
                ORDER BY review_count DESC
                LIMIT 10;
                """

            elif "Category Change" in query_type:
                query = f"""
                -- {query_type}
                SELECT user_id, category, DATE_TRUNC('year', record_timestamp) AS year, COUNT(*) AS review_count
                FROM amazon_reviews
                WHERE record_timestamp BETWEEN '{start_date.date()}' AND '{end_date.date()}'
                AND user_id BETWEEN '{random_user_start}' AND '{random_user_end}'
                GROUP BY user_id, category, year
                ORDER BY user_id, year, review_count DESC;
                """

            elif "Short Reviews" in query_type:
                query = f"""
                -- {query_type}
                SELECT user_id, COUNT(*) AS one_word_reviews
                FROM amazon_reviews
                WHERE record_timestamp BETWEEN '{start_date.date()}' AND '{end_date.date()}'
                AND user_id BETWEEN '{random_user_start}' AND '{random_user_end}'
                AND LENGTH(review_body) - LENGTH(REPLACE(review_body, ' ', '')) = 0
                GROUP BY user_id
                ORDER BY one_word_reviews DESC
                LIMIT 10;
                """

            elif "Review Length" in query_type:
                query = f"""
                -- {query_type}
                SELECT user_id, AVG(LENGTH(review_body)) AS avg_review_length
                FROM amazon_reviews
                WHERE record_timestamp BETWEEN '{start_date.date()}' AND '{end_date.date()}'
                AND user_id BETWEEN '{random_user_start}' AND '{random_user_end}'
                GROUP BY user_id
                ORDER BY avg_review_length DESC
                LIMIT 10;
                """

            elif "Helpful Votes" in query_type:
                query = f"""
                -- {query_type}
                SELECT user_id, SUM(helpful_vote) AS total_helpful_votes
                FROM amazon_reviews
                WHERE record_timestamp BETWEEN '{start_date.date()}' AND '{end_date.date()}'
                AND user_id BETWEEN '{random_user_start}' AND '{random_user_end}'
                GROUP BY user_id
                ORDER BY total_helpful_votes DESC
                LIMIT 10;
                """

            elif "Most Product Reviews" in query_type:
                query = f"""
                -- {query_type}
                SELECT user_id, asin, COUNT(*) AS review_count
                FROM amazon_reviews
                WHERE record_timestamp BETWEEN '{start_date.date()}' AND '{end_date.date()}'
                AND user_id BETWEEN '{random_user_start}' AND '{random_user_end}'
                GROUP BY user_id, asin
                ORDER BY review_count DESC
                LIMIT 10;
                """

            # Append query to list
            query_templates.append(query)
    # Save queries to file
    sql_file_path = f"data/query/{args.output}"
    with open(sql_file_path, "w", encoding="utf-8") as file:
        for query in query_templates:
            file.write(query + "\n\n")
        
    print(f"SQL queries saved to {sql_file_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate queries for Amazon Review data.")
    parser.add_argument("--query_type", type=str, choices=['range', 'knn', 'point', 'insert', 'insert_point'], required=True, help="Type of query to generate (range or knn).")
    parser.add_argument("--n_queries", type=int, required=True, help="Number of queries to generate.")
    parser.add_argument("--dimensions", type=int, required=True, help="Number of dimensions for the data points.")
    parser.add_argument("--distribution", type=str, required=True, help="Distribution of the query centers (uniform, normal, skewed, and some real datasets).")
    parser.add_argument("--output", type=str, required=True, help="The output file path of the generated query.")
    parser.add_argument("--bounds", type=float, nargs=2, action='append', required=False, help="Bounds for each dimension. Use twice for two dimensions.")
    
    # Only for range queries
    parser.add_argument("--query_range", type=float, nargs='+', help="Range for each dimension in range queries. Provide one value per dimension.")
    
    # Optional for skewed distribution
    parser.add_argument("--skewness", type=int, default=1, help="Skewness factor for skewed distribution. Default is 1.0.")

    # Optional for point query
    parser.add_argument("--data_file_name", type=str, help="For point query to sample data.")

    # Only for insert_point
    parser.add_argument("--frequency", type=int, nargs='+', help="Frequency of insertions and point queries.")

    args = parser.parse_args()

    if args.query_type == 'range':
        if not args.query_range:
            parser.error("--query_range is required for range queries.")
        generate_queries(args)


if __name__ == "__main__":
    main()

# python tools/query_generator_amazon.py --data_file_name /media/liuguanli/T7/Ubuntu_Datasets/amazon_review/2023/amazon_review_all.csv --query_type range --n_queries 20 --dimensions 2 --distribution normal --bounds 0 1 --bounds 0 1 --query_range 0.1 0.1

