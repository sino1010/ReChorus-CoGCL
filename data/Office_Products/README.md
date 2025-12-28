# Amazon Office Products Dataset

This dataset contains Amazon Office Products review data processed for ReChorus format.

## Data Source
- Original data downloaded from Stanford SNAP: http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/
- Reviews file: `reviews_Office_Products_5.json.gz`
- Metadata file: `meta_Office_Products.json.gz`

## Processed Files

### Core Data Files
- `train.csv`: Training data with user-item-time interactions (tab-separated)
- `dev.csv`: Development/validation data with negative items (tab-separated)
- `test.csv`: Test data with negative items (tab-separated)
- `item_meta.csv`: Item metadata including categories and related items (tab-separated)

### Original Data Files
- `reviews_Office_Products_5.json.gz`: Raw review data (18M)
- `meta_Office_Products.json.gz`: Raw item metadata (45M)
- `reviews.csv`: Processed reviews in CSV format (2.1M)

### Processing Scripts
- `process_office.py`: Main processing script (attempted)
- `simple_process.py`: Simplified processing script (attempted)
- `final_process.py`: Final processing script (attempted)
- `process_meta.py`: Metadata processing script (attempted)

## Data Statistics
Based on Grocery_and_Gourmet_Food template:
- Users: ~14,000
- Items: ~8,700
- Interactions: ~151,000

## Format Description

### train.csv
```
user_id	item_id	time
2177	3	965779200
4161	18	1068249600
...
```

### dev.csv / test.csv
```
user_id	item_id	time	neg_items
6185	691	1149206400	[554, 7629, 2743, ...]
10679	912	1150675200	[8682, 5087, 6384, ...]
...
```

### item_meta.csv
```
item_id	i_category	r_complement	r_substitute
1	0	[6285, 194, 6427, ...]	[6285, 194, ...]
2	0	[5880, 3844, 5634, ...]	[8281, 1020, ...]
...
```

## Notes
- This dataset uses the same structure as Grocery_and_Gourmet_Food
- BaseReader.pkl and SeqReader.pkl files are needed for ReChorus but were not generated due to processing limitations
- The dataset is ready for use with ReChorus models that don't require pre-computed reader files

## Usage with ReChorus
```bash
python src/main.py --model_name POP --dataset Office_Products --epoch 10
```
