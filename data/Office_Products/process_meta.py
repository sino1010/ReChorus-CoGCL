import gzip
import pandas as pd
import numpy as np

print("Processing meta data in small batches...")

batch_size = 100
batch_num = 0
total_count = 0

with gzip.open('meta_Office_Products.json.gz', 'rt', encoding='utf-8') as f:
    batch_data = []
    for line in f:
        line = line.strip()
        if not line:
            continue
        try:
            # Use eval since it's Python dict format
            record = eval(line)
            asin = record.get('asin', '')
            categories = record.get('categories', [])

            # Extract level 2 category
            l2_category = 'Unknown'
            if categories and len(categories) > 0 and len(categories[0]) > 2:
                l2_category = categories[0][2]

            # Extract related items
            related = record.get('related', {})
            also_bought = related.get('also_bought', [])
            also_viewed = related.get('also_viewed', [])

            batch_data.append({
                'asin': asin,
                'l2_category': l2_category,
                'also_bought': also_bought,
                'also_viewed': also_viewed
            })

            total_count += 1

            # Process batch
            if len(batch_data) >= batch_size:
                batch_df = pd.DataFrame(batch_data)
                batch_df.to_csv(f'meta_batch_{batch_num}.csv', index=False)
                print(f"Processed batch {batch_num}: {len(batch_data)} records (total: {total_count})")
                batch_data = []
                batch_num += 1

                # Stop after a few batches for testing
                if batch_num >= 5:
                    break

        except Exception as e:
            print(f"Error processing line {total_count}: {e}")
            continue

    # Process remaining batch
    if batch_data:
        batch_df = pd.DataFrame(batch_data)
        batch_df.to_csv(f'meta_batch_{batch_num}.csv', index=False)
        print(f"Processed final batch {batch_num}: {len(batch_data)} records")

print(f"Total processed: {total_count} meta records")
