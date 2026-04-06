import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

def auto_align_tables(tables):
    """
    Group types into broad categories
    Check for catastrophic mismatches
    """
    col_categories = {}
    cols_to_drop = set()
    
    for t in tables:
        for field in t.schema:
            if field.name in cols_to_drop:
                continue
            
            # Group types into broad categories
            type_str = str(field.type).lower()
            if 'int' in type_str or 'float' in type_str or 'double' in type_str:
                broad_category = 'numeric'
            elif 'string' in type_str or 'binary' in type_str or 'utf8' in type_str:
                broad_category = 'string'
            elif 'timestamp' in type_str or 'date' in type_str or 'time' in type_str:
                broad_category = 'datetime'
            else:
                broad_category = 'other'
            
            # Check for catastrophic mismatches (e.g., numeric in File 1, string in File 2)
            if field.name not in col_categories:
                col_categories[field.name] = broad_category
            elif col_categories[field.name] != broad_category:
                cols_to_drop.add(field.name)
    
    if cols_to_drop:
        drop_list = list(cols_to_drop)
        print(f"Dropping columns with mixed types across files: {drop_list}")
        # Drop the corrupted columns from every table that has them
        return [t.drop([c for c in drop_list if c in t.column_names]) for t in tables]
    
    return tables


def compile_master_datasets():
    print("Compiling Training Data...")
    train_files = [
        "data/train_data/telemetry_2026-01-01_2026-01-10.parquet",
        "data/train_data/telemetry_2026-01-11_2026-01-20.parquet",
        "data/train_data/telemetry_2026-02-01_2026-02-10.parquet",
        "data/train_data/telemetry_2026-02-11_2026-02-20.parquet",
        "data/train_data/telemetry_2026-03-01_2026-03-11.parquet"
    ]
    
    # Read tables
    train_tables = [pq.read_table(f) for f in train_files]
    
    # Automatically detect and drop schema clashes
    train_tables = auto_align_tables(train_tables)
    
    # Concatenate
    train_table = pa.concat_tables(train_tables, promote_options='permissive')
    pq.write_table(train_table, "train_data/master_train.parquet")
    print(f"Saved master_train.parquet ({train_table.num_rows:,} rows)")

    print("\nCompiling Testing Data...")
    test_files = [
        "data/test_data/telemetry_2026-01-21_2026-01-31.parquet",
        "data/test_data/telemetry_2026-02-21_2026-02-28.parquet",
        "data/test_data/telemetry_2026-03-12_2026-03-20.parquet"
    ]
    
    test_tables = [pq.read_table(f) for f in test_files]
    test_tables = auto_align_tables(test_tables)
    
    test_table = pa.concat_tables(test_tables, promote_options='permissive')
    pq.write_table(test_table, "test_data/master_test.parquet")
    print(f"Saved master_test.parquet ({test_table.num_rows:,} rows)")

if __name__ == "__main__":
    compile_master_datasets()

    # Load the individual CSV files
    df_jan = pd.read_csv('summaries/smry_jan_train_ordered.csv')
    df_feb = pd.read_csv('summaries/smry_feb_train_ordered.csv')
    df_mar = pd.read_csv('summaries/smry_mar_train_ordered.csv')

    # Concatenate them into a single DataFrame
    df_combined = pd.concat([df_jan, df_feb, df_mar], ignore_index=True)

    # Convert the date column to datetime objects 
    # (This ensures it sorts chronologically, not alphabetically)
    df_combined['date'] = pd.to_datetime(df_combined['date'])

    df_combined = df_combined.sort_values(by=['vehicle', 'date']).reset_index(drop=True)

    df_combined.to_csv('smry_train.csv', index=False)

    print(f"Saved to smry_train.csv")