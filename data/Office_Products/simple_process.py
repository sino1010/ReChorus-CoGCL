import os
import gzip
import json
import pandas as pd
import numpy as np
from datetime import datetime
import gc

DATASET = 'Office_Products'
RAW_PATH = './'
NEG_ITEMS = 99
RANDOM_SEED = 0

print("Processing Amazon Office Products dataset (simple version)...")

# Step 1: Load reviews data in chunks and save basic info
print("Step 1: Processing reviews data...")

reviews_data = []
chunk_size = 5000
chunk_count = 0

with gzip.open(os.path.join(RAW_PATH, 'reviews_Office_Products_5.json.gz'), 'rt', encoding='utf-8') as f:
    chunk = []
    for line in f:
        try:
            record = json.loads(line.strip())
            chunk.append({
                'user_id': record['reviewerID'],
                'item_id': record['asin'],
                'time': record['unixReviewTime']
            })

            if len(chunk) >= chunk_size:
                reviews_data.extend(chunk)
                chunk = []
                chunk_count += 1
                print(f"Processed {chunk_count * chunk_size} reviews...")

                # Save intermediate results periodically
                if chunk_count % 10 == 0:
                    temp_df = pd.DataFrame(reviews_data)
                    temp_df.to_csv(f'temp_reviews_{chunk_count}.csv', index=False)
                    reviews_data = []
                    gc.collect()

        except json.JSONDecodeError:
            continue

    # Process remaining chunk
    if chunk:
        reviews_data.extend(chunk)

# Combine all chunks
if os.path.exists('temp_reviews_10.csv'):
    all_dfs = []
    for i in range(1, chunk_count//10 + 2):
        temp_file = f'temp_reviews_{i*10}.csv'
        if os.path.exists(temp_file):
            all_dfs.append(pd.read_csv(temp_file))
            os.remove(temp_file)

    if reviews_data:
        all_dfs.append(pd.DataFrame(reviews_data))

    reviews_df = pd.concat(all_dfs, ignore_index=True)
else:
    reviews_df = pd.DataFrame(reviews_data)

print(f"Total reviews loaded: {len(reviews_df)}")

# Remove duplicates and sort
reviews_df = reviews_df.drop_duplicates(['user_id', 'item_id', 'time'])
reviews_df = reviews_df.sort_values(by=['time', 'user_id']).reset_index(drop=True)

print(f"After deduplication: {len(reviews_df)}")

# Re-index users and items
np.random.seed(RANDOM_SEED)

uids = sorted(reviews_df['user_id'].unique())
user2id = dict(zip(uids, range(1, len(uids) + 1)))
iids = sorted(reviews_df['item_id'].unique())
item2id = dict(zip(iids, range(1, len(iids) + 1)))

reviews_df['user_id'] = reviews_df['user_id'].apply(lambda x: user2id[x])
reviews_df['item_id'] = reviews_df['item_id'].apply(lambda x: item2id[x])

print(f"Users: {len(uids)}, Items: {len(iids)}")

# Save basic interaction data
reviews_df.to_csv('interactions.csv', index=False)
print("Saved interactions.csv")

# Free memory
del reviews_df
gc.collect()

print("Processing completed!")
