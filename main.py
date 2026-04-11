import numpy as np
import pandas as pd
import gc
from catboost import CatBoostRegressor
from sklearn.model_selection import KFold
from feature_engineering import build_shift_features

# ------------------ LOADING DATA ------------------
print("Loading data")
df_train = pd.read_parquet("data/train_data/master_train.parquet")
df_test = pd.read_parquet("data/test_data/master_test.parquet")
smry_train = pd.read_csv("data/smry_train.csv")
smry_train['operational_day'] = pd.to_datetime(smry_train['date']).dt.date

print("Loading feature data")
is_loaded_train = pd.read_parquet("feature_data/tf_train_loaded.parquet")
is_loaded_test = pd.read_parquet("feature_data/tf_test_loaded.parquet")
route_train = pd.read_parquet("feature_data/route_train_minimal.parquet")
route_test = pd.read_parquet("feature_data/route_test_minimal.parquet")


# ------------------ FINAL DATASET ------------------
final_data_train = build_shift_features(df_train, is_loaded_train, route_train, smry_train, is_train=True)
final_data_test = build_shift_features(df_test, is_loaded_test, route_test, None, is_train=False)

del df_train, df_test, is_loaded_train, is_loaded_test
gc.collect()

print(f"Train  data: {final_data_train.shape}, Test data: {final_data_test.shape}")


# --- SETUP AVERAGES & DATA PREP ---
median_fuel = final_data_train['fuel_used'].median()
low_50_mean = final_data_train[final_data_train['fuel_used'] <= median_fuel]['fuel_used'].mean()
global_mean = final_data_train['fuel_used'].mean()
SMOOTHING_WEIGHT = 5.0  

# --- FEATURE ENGINEERING ---
for df in [final_data_train, final_data_test]:
    df['work_intensity'] = (df['distance_sum'] * (df['alt_diff_std'] + 1)).astype('float32')
    df['vehicle'] = df['vehicle'].astype(str)
    df['shift'] = df['shift'].astype(str)
    if 'dominant_route' in df.columns:
        df['dominant_route'] = df['dominant_route'].astype(str)

# --- TARGET ENCODING ---
final_data_train = final_data_train.sort_values(['vehicle', 'operational_day']).reset_index(drop=True)
final_data_train['shifted_fuel'] = final_data_train.groupby('vehicle')['fuel_used'].shift(1)
final_data_train['exp_sum'] = final_data_train.groupby('vehicle')['shifted_fuel'].cumsum().fillna(0)
final_data_train['exp_count'] = final_data_train.groupby('vehicle')['shifted_fuel'].cumcount()
final_data_train['vehicle_target_enc'] = (final_data_train['exp_sum'] + (global_mean * SMOOTHING_WEIGHT)) / (final_data_train['exp_count'] + SMOOTHING_WEIGHT)

last_known = final_data_train.groupby('vehicle').tail(1).set_index('vehicle')
full_smoothed_means = (last_known['exp_sum'] + last_known['fuel_used'] + (global_mean * SMOOTHING_WEIGHT)) / (last_known['exp_count'] + 1 + SMOOTHING_WEIGHT)
final_data_test['vehicle_target_enc'] = final_data_test['vehicle'].map(full_smoothed_means).fillna(low_50_mean)

# --- THE FEATURE LIST ---
FEATURES_CAT = [
    'is_engine_on_sum', 'distance_sum', 'load_intensity_ratio', 'speed_mean', 'speed_max', 
    'idle_ratio', 'distance_per_engine_sec', 'alt_diff_std', 'load_work_z_sum', 'loaded_sec_sum',
    'stop_go_event_sum', 'work_intensity', 'mineral_stock_to_loading_sec_sum',         
    'loading_to_mineral_stock_sec_sum', 'loading_to_ob_dump_sec_sum', 'ob_dump_to_loading_sec_sum',
    'dominant_route', 'vehicle_target_enc', 'vehicle', 'shift', 'shift_order_first'
]

existing_feats = [f for f in FEATURES_CAT if f in final_data_train.columns]
CAT_VARS = ['vehicle', 'shift', 'dominant_route']

# --- 3-Fold Training ---
kf = KFold(n_splits=3, shuffle=True, random_state=42)
oof_preds = np.zeros(len(final_data_train))
test_preds_accumulated = np.zeros(len(final_data_test))

for fold, (train_idx, val_idx) in enumerate(kf.split(final_data_train)):
    print(f"Fold {fold+1} training...")
    
    model = CatBoostRegressor(
        iterations=10000, 
        learning_rate=0.01, 
        depth=6, 
        l2_leaf_reg=10,
        loss_function='RMSE', 
        random_seed=42+fold, 
        verbose=1000, 
        cat_features=CAT_VARS
    )
    
    model.fit(
        final_data_train.iloc[train_idx][existing_feats], final_data_train.iloc[train_idx]['fuel_used'],
        eval_set=(final_data_train.iloc[val_idx][existing_feats], final_data_train.iloc[val_idx]['fuel_used']),
        early_stopping_rounds=100, 
        use_best_model=True
    )
    
    oof_preds[val_idx] = model.predict(final_data_train.iloc[val_idx][existing_feats])
    test_preds_accumulated += model.predict(final_data_test[existing_feats])

print(f"\nFinal OOF RMSE: {np.sqrt(np.mean((oof_preds - final_data_train['fuel_used'])**2)):.4f}")

# --- Submission Generation ---
final_data_test['fuel_pred'] = np.clip(test_preds_accumulated / 3, 0, 450)
final_data_test.loc[final_data_test['distance_sum'] < 2, 'fuel_pred'] = 0
final_data_test['date'] = pd.to_datetime(final_data_test['operational_day']).dt.strftime('%Y-%m-%d')

submission = pd.merge(pd.read_csv("id_mapping_new.csv"), final_data_test[['vehicle', 'date', 'shift', 'fuel_pred']], on=['vehicle', 'date', 'shift'], how='left')
submission['fuel_used'] = submission.apply(lambda row: full_smoothed_means.get(row['vehicle'], low_50_mean) if pd.isna(row['fuel_pred']) else row['fuel_pred'], axis=1)
submission[['id', 'fuel_used']].to_csv('catboost_final.csv', index=False)