import pandas as pd
import numpy as np
import gc

# ------------------ LOADING DATA ------------------
df_train = pd.read_parquet("data/train_data/master_train.parquet")
df_test = pd.read_parquet("data/test_data/master_test.parquet")
is_loaded_train = pd.read_parquet("feature_data/tf_train_loaded.parquet")
is_loaded_test = pd.read_parquet("feature_data/tf_test_loaded.parquet")
route_train = pd.read_parquet("feature_data/route_train_minimal.parquet")
route_test = pd.read_parquet("feature_data/route_test_minimal.parquet")
smry_train = pd.read_csv("data/smry_train.csv")
smry_train['operational_day'] = pd.to_datetime(smry_train['date']).dt.date

# ------------------ FEATURE ENGINEERING ------------------
def downcast_df(df):
    """Reduces memory usage by downcasting dtypes."""
    fcols = df.select_dtypes('float').columns
    icols = df.select_dtypes('integer').columns
    df[fcols] = df[fcols].apply(pd.to_numeric, downcast='float')
    df[icols] = df[icols].apply(pd.to_numeric, downcast='integer')
    return df

def build_shift_features(df, is_loaded_df, route_df, smry_data=None, is_train=True):
    """Builds memory-optimized shift-level features for train and test data."""
    mode_label = "TRAIN" if is_train else "TEST"
    print(mode_label)

    # ------------------ CLEANING & INITIAL DOWNCAST ------------------
    if 'shift_dpr' in df.columns:
        df = df.rename(columns={'shift_dpr': 'shift'})
        
    # Filter early to reduce row count before categorization
    df = df[df['vehicle'].str.startswith('Dump', na=False)].copy()
    df = df[(df['speed'] >= 0) & (df['speed'] <= 45)]

    # GPS Quality Filters
    df = df[
        (df["satellites"] >= 8) &
        (df["gnss_pdop"] <= 2.5) &
        (df["gnss_hdop"] <= 1.5) &
        (df["gsm_signal"] >= 30)
    ]

    df = df.sort_values(["vehicle", "ts"]).reset_index(drop=True)
    
    # Categorize after filtering so categories match only the relevant vehicles
    df['vehicle'] = df['vehicle'].astype('category')
    df['shift'] = df['shift'].astype('category')

    # Initial downcast to float32/int
    df = downcast_df(df)

    df["dt"] = df.groupby("vehicle")["ts"].diff().dt.total_seconds().astype('float32')
    df = df[(df["dt"] > 0) & (df["dt"] <= 120)]

    df["operational_day"] = (df["ts"] + pd.Timedelta(hours=2)).dt.date
    shift_order_map = {'C': 1, 'A': 2, 'B': 3}
    df['shift_order'] = df['shift'].map(shift_order_map).astype('int8')

    # ------------------ KINEMATICS & STATES ------------------
    df["distance"] = df["disthav"].clip(0, 200).astype('float32')
    df["alt_diff"] = df.groupby("vehicle")["altitude"].diff().fillna(0).clip(-50, 50).astype('float32')
    df["slope"] = (df["alt_diff"] / (df["distance"] + 1e-3)).astype('float32')

    for ax in ['x', 'y', 'z']:
        df[f'jerk_{ax}'] = (df.groupby("vehicle")[f'axis_{ax}'].diff() / (df["dt"] + 1e-3)).astype('float32')
    df.drop(columns=['axis_x', 'axis_y', 'axis_z'], inplace=True)

    df['jerk_net'] = np.sqrt(df['jerk_x']**2 + df['jerk_y']**2 + df['jerk_z']**2).astype('float32')

    engine_on_mask = ((df['external_voltage'] >= 26.5) | ((df['speed'] > 0.5) & (df['ignition'] == 1)))
    df['is_engine_on'] = (engine_on_mask.astype('uint8') * df['dt']).astype('float32')
    
    idling_mask = (engine_on_mask & ((df['speed'] < 0.5) | (df['distance'] < 1)))
    df['is_idling'] = (idling_mask.astype('uint8') * df['dt']).astype('float32')

    df['stop_go_event'] = ((df.groupby('vehicle')['speed'].shift(1) < 0.5) & (df['speed'] >= 0.5)).fillna(0).astype('uint8')

    # Remove raw sensors no longer needed
    df.drop(columns=['external_voltage', 'ignition', 'disthav', 'satellites', 'gnss_pdop', 'gnss_hdop', 'gsm_signal'], inplace=True)

    # ------------------ LOAD & ROUTE MERGING ------------------
    # Synchronize vehicle categories to avoid MergeError
    is_loaded_df['is_loaded'] = is_loaded_df['is_loaded'].astype('uint8')
    is_loaded_df['vehicle'] = is_loaded_df['vehicle'].astype(df['vehicle'].dtype)
    is_loaded_df = is_loaded_df.sort_values(['ts','vehicle'])

    df = pd.merge_asof(df.sort_values('ts'), is_loaded_df[['vehicle','ts','is_loaded']], 
                       on='ts', by='vehicle', direction='backward')

    moving_mask = df['speed'] > 0.5
    loaded_mask = df['is_loaded'] == 1

    df['loaded_sec'] = (loaded_mask * df['dt']).astype('float32')
    df['load_work_z'] = np.where((df['alt_diff'] > 0) & loaded_mask, df['alt_diff'], 0).astype('float32')
    df['load_event'] = ((df.groupby('vehicle')['is_loaded'].shift(1).fillna(0) == 0) & loaded_mask).astype('uint8')

    df['loaded_speed_weighted'] = np.where(loaded_mask & moving_mask, df['speed'] * df['dt'], 0).astype('float32')
    df['empty_speed_weighted'] = np.where((~loaded_mask) & moving_mask, df['speed'] * df['dt'], 0).astype('float32')
    df['loaded_moving_dt'] = np.where(loaded_mask & moving_mask, df['dt'], 0).astype('float32')
    df['empty_moving_dt'] = np.where((~loaded_mask) & moving_mask, df['dt'], 0).astype('float32')
    df['dist_loaded'] = (loaded_mask * df['distance']).astype('float32')

    # Synchronize route categories
    route_df['route_template'] = route_df['route_template'].astype('category')
    route_df['vehicle'] = route_df['vehicle'].astype(df['vehicle'].dtype)
    route_df = route_df.sort_values(['ts', 'vehicle'])

    df = pd.merge_asof(df.sort_values('ts'), route_df[['vehicle', 'ts', 'route_template']], 
                       on='ts', by='vehicle', direction='backward')

    routes = ['mineral_stock_to_loading', 'loading_to_mineral_stock', 'loading_to_ob_dump', 'ob_dump_to_loading']
    for r in routes:
        df[f'{r}_sec'] = np.where(df['route_template'] == r, df['dt'], 0).astype('float32')

    # ------------------ AGGREGATION ------------------
    agg_dict = {
        'dt': 'sum', 'distance': 'sum', 'loaded_sec': 'sum', 'is_engine_on': 'sum',
        'is_idling': 'sum', 'stop_go_event': 'sum', 'speed': ['mean', 'max'],
        'alt_diff': 'std', 'load_work_z': 'sum', 'shift_order': 'first',
        'load_event': 'sum', 'loaded_speed_weighted': 'sum', 'empty_speed_weighted': 'sum',
        'loaded_moving_dt': 'sum', 'empty_moving_dt': 'sum', 'dist_loaded': 'sum'
    }
    for r in routes: agg_dict[f'{r}_sec'] = 'sum'

    shift_features = df.groupby(['vehicle', 'operational_day', 'shift'], observed=True).agg(agg_dict)
    shift_features.columns = ['_'.join(col).strip() if isinstance(col, tuple) else col + '_sum' for col in shift_features.columns]
    
    shift_features['dominant_route'] = df.groupby(['vehicle', 'operational_day', 'shift'], observed=True)['route_template'].agg(
        lambda x: x.mode()[0] if not x.mode().empty else 'empty'
    ).astype('category').values
    shift_features = shift_features.reset_index()

    del df
    gc.collect()

    # ------------------ DERIVED RATIOS ------------------
    shift_features['idle_ratio'] = (shift_features['is_idling_sum'] / (shift_features['is_engine_on_sum'] + 1e-3)).astype('float32')
    shift_features['distance_per_engine_sec'] = (shift_features['distance_sum'] / (shift_features['is_engine_on_sum'] + 1e-3)).astype('float32')
    shift_features['avg_loaded_speed'] = (shift_features['loaded_speed_weighted_sum'] / (shift_features['loaded_moving_dt_sum'] + 1e-3)).astype('float32')
    shift_features['avg_empty_speed'] = (shift_features['empty_speed_weighted_sum'] / (shift_features['empty_moving_dt_sum'] + 1e-3)).astype('float32')
    shift_features['load_intensity_ratio'] = (shift_features['dist_loaded_sum'] / (shift_features['distance_sum'] + 1e-3)).astype('float32')
    
    cols_to_drop = ['loaded_speed_weighted_sum', 'empty_speed_weighted_sum', 'loaded_moving_dt_sum', 'empty_moving_dt_sum', 'load_event_sum']
    shift_features.drop(columns=cols_to_drop, inplace=True)

    # ------------------ FINALIZING ------------------
    if is_train:
        # Match categories for final merge with summary data
        smry_data['vehicle'] = smry_data['vehicle'].astype(shift_features['vehicle'].dtype)
        smry_data['shift'] = smry_data['shift'].astype(shift_features['shift'].dtype)
        data = shift_features.merge(smry_data[['vehicle', 'operational_day', 'shift', 'acons']], 
                                    on=['vehicle', 'operational_day', 'shift'], how='inner')
        data = data.rename(columns={'acons': 'fuel_used'})
    else:
        data = shift_features

    return downcast_df(data)