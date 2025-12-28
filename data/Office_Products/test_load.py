import gzip
import json

# Test loading a few records
def test_load_reviews():
    count = 0
    with gzip.open('reviews_Office_Products_5.json.gz', 'rt', encoding='utf-8') as f:
        for line in f:
            try:
                record = json.loads(line.strip())
                print(f"Sample record {count}: {record.keys()}")
                if count >= 2:
                    break
                count += 1
            except json.JSONDecodeError as e:
                print(f"Error parsing line: {e}")
                break

def test_load_meta():
    count = 0
    with gzip.open('meta_Office_Products.json.gz', 'rt', encoding='utf-8') as f:
        for line in f:
            try:
                # Remove trailing comma if present
                line = line.strip().rstrip(',')
                if line:
                    record = json.loads(line)
                    print(f"Sample meta record {count}: {record.keys()}")
                    if count >= 2:
                        break
                    count += 1
            except json.JSONDecodeError as e:
                print(f"Error parsing meta line: {e}")
                print(f"Line content: {line[:100]}...")
                break

if __name__ == "__main__":
    print("Testing reviews file...")
    test_load_reviews()
    print("\nTesting meta file...")
    test_load_meta()
