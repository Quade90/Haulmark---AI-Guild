"""
Concatenate all the parquet files in the train and test folders into master_train.parquet and master_test.parquet respectively.
"""

import pandas as pd
import glob

# -------------------------
# TRAIN LOOP
# -------------------------
train_path = "data/train/*.parquet"
train_files = glob.glob(train_path)

print(f"\nTRAIN FILES FOUND: {len(train_files)}")

train_dfs = []

for f in train_files:
    print(f"Reading: {f}")
    df = pd.read_parquet(f)

    df = df[df['vehicle'].str.startswith('Dump', na=False)]

    train_dfs.append(df)

train_df = pd.concat(train_dfs, ignore_index=True)

print(f"Train rows AFTER dumper filter: {len(train_df)}")

train_df = train_df.sort_values(['vehicle', 'ts']).reset_index(drop=True)

train_df['gsm_operator'] = train_df['gsm_operator'].astype(str)

train_df.to_parquet("data/train/master_train.parquet")

print("Saved dumper-only master_train.parquet")

# -------------------------
# TEST LOOP
# -------------------------
test_path = "data/test/*.parquet"
test_files = glob.glob(test_path)

print(f"\nTEST FILES FOUND: {len(test_files)}")

test_dfs = []

for f in test_files:
    print(f"Reading: {f}")
    df = pd.read_parquet(f)

    df = df[df['vehicle'].str.startswith('Dump', na=False)]

    test_dfs.append(df)

test_df = pd.concat(test_dfs, ignore_index=True)

print(f"Test rows AFTER dumper filter: {len(test_df)}")

test_df = test_df.sort_values(['vehicle', 'ts']).reset_index(drop=True)

test_df['gsm_operator'] = test_df['gsm_operator'].astype(str)

test_df.to_parquet("data/test/master_test.parquet")

print("Saved dumper-only master_test.parquet")

print(len(train_df))
print(len(test_df))