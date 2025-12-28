import pandas as pd
import numpy as np
from datetime import datetime
import gc

print("Final processing of Amazon Office Products dataset...")

# Load reviews data
print("Loading reviews data...")
reviews_df = pd.read_csv('reviews.csv', header=None, names=['user_id', 'item_id', 'time'])
print(f"Loaded {len(reviews_df)} interactions")

# Remove duplicates
print("Removing duplicates...")
reviews_df = reviews_df.drop_duplicates()
print(f"After deduplication: {len(reviews_df)} interactions")

# Sort by time and user_id
print("Sorting data...")
reviews_df = reviews_df.sort_values(['time', 'user_id']).reset_index(drop=True)

# Re-index users and items (start from 1)
print("Re-indexing users and items...")
user_ids = sorted(reviews_df['user_id'].unique())
user2id = {old_id: new_id for new_id, old_id in enumerate(user_ids, 1)}

item_ids = sorted(reviews_df['item_id'].unique())
item2id = {old_id: new_id for new_id, old_id in enumerate(item_ids, 1)}

reviews_df['user_id'] = reviews_df['user_id'].map(user2id)
reviews_df['item_id'] = reviews_df['item_id'].map(item2id)

print(f"Users: {len(user_ids)}, Items: {len(item_ids)}")

# Create interaction sets for leave-one-out split
print("Creating interaction sets...")
clicked_item_set = {}
for user_id, group in reviews_df.groupby('user_id'):
    clicked_item_set[user_id] = set(group['item_id'])

# Leave-one-out splitting
print("Performing leave-one-out split...")
np.random.seed(0)

# For each user, leave one interaction out
leave_one_df = reviews_df.groupby('user_id').tail(1).copy()
remaining_df = reviews_df.drop(leave_one_df.index)

# Split remaining data into dev and test
dev_df = remaining_df.groupby('user_id').tail(1).copy()
train_df = remaining_df.drop(dev_df.index)

# Add negative items for dev and test
print("Adding negative items...")
n_items = len(item_ids)

def add_negatives(df, n_neg=99):
    neg_items_list = []
    for _, row in df.iterrows():
        user_id = row['user_id']
        clicked_items = clicked_item_set[user_id]

        neg_items = []
        attempts = 0
        while len(neg_items) < n_neg and attempts < n_neg * 10:
            neg_item = np.random.randint(1, n_items + 1)
            if neg_item not in clicked_items:
                neg_items.append(neg_item)
            attempts += 1

        neg_items_list.append(neg_items)

    df_copy = df.copy()
    df_copy['neg_items'] = neg_items_list
    return df_copy

dev_df = add_negatives(dev_df)
test_df = add_negatives(leave_one_df)  # test uses the leave-one-out items

print(f"Train: {len(train_df)}, Dev: {len(dev_df)}, Test: {len(test_df)}")

# Save datasets
print("Saving datasets...")
train_df[['user_id', 'item_id', 'time']].to_csv('train.csv', sep='\t', index=False)
dev_df[['user_id', 'item_id', 'time', 'neg_items']].to_csv('dev.csv', sep='\t', index=False)
test_df[['user_id', 'item_id', 'time', 'neg_items']].to_csv('test.csv', sep='\t', index=False)

print("Processing completed!")

# Create basic item_meta.csv (simplified version)
print("Creating basic item metadata...")
item_meta_df = pd.DataFrame({
    'item_id': range(1, len(item_ids) + 1),
    'i_category': [0] * len(item_ids),  # Default category
    'r_complement': [[] for _ in range(len(item_ids))],  # Empty lists
    'r_substitute': [[] for _ in range(len(item_ids))]   # Empty lists
})

item_meta_df.to_csv('item_meta.csv', sep='\t', index=False)
print("Saved item_meta.csv")

print("All done!")
