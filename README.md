# HaulMark — Dumper Fuel Consumption Prediction

Mindshift Analytics × AI & SW Guild, IIT Madras  
Team cLaude · Jason · Ajay · Diyaansh  

---

## Overview

This repository contains an end-to-end pipeline for predicting fuel consumption per truck per shift using:
- High-frequency GPS telemetry
- Spatial mine geometry
- Refuelling transaction records

Final leaderboard RMSE: 578

---

## Execution Pipeline

Run the scripts in the following order:

1. python compile.py  
2. python region_identifier.py  
3. python is_loaded.py  
4. python route_id.py  
5. python main.py  

Each step produces intermediate outputs required by the next stage.

---

## Repository Structure

```
.
├── data/
│   ├── train/
│   ├── test/
│   ├── smry_train.csv
│
├── feature_data/
│   ├── tf_train_loaded.parquet
│   ├── tf_test_loaded.parquet
│   ├── route_train_minimal.parquet
│   ├── route_test_minimal.parquet
│
├── region_maps/
│   ├── train/
│   ├── test/
│
├── compile.py
├── region_identifier.py
├── is_loaded.py
├── route_id.py
├── feature_engineering.py
├── main.py
```

---

## Step Descriptions

### 1. compile.py

Purpose:
- Concatenate telemetry files into master datasets
- Handle schema inconsistencies
- Generate training summary file

Outputs:
- data/train/master_train.parquet  
- data/test/master_test.parquet  
- data/smry_train.csv  

---

### 2. region_identifier.py

Purpose:
- Identify spatial regions such as loading zones, dump zones, and haul roads
- Uses clustering and spatial map data

Outputs:
- region_maps/train/*.gpkg  
- region_maps/test/*.gpkg  

---

### 3. is_loaded.py

Purpose:
- Determine load status (loaded / empty) for each telemetry point
- Uses dwell time, spatial regions, and motion signals

Outputs:
- feature_data/tfs_train_loaded.parquet  
- feature_data/tfs_test_loaded.parquet  

Important:
These files must be renamed after execution:

```
feature_data/tfs_train_loaded.parquet → feature_data/tf_train_loaded.parquet
feature_data/tfs_test_loaded.parquet → feature_data/tf_test_loaded.parquet
```

---

### 4. route_id.py

Purpose:
- Assign route IDs and route templates based on load transitions and spatial zones

Outputs:
- feature_data/route_train_minimal.parquet  
- feature_data/route_test_minimal.parquet  

---

### 5. main.py

Purpose:
- Perform feature engineering
- Train CatBoost model
- Generate predictions

Output:
- catboost_final.csv  

---

## Required Files Before Training

Ensure the following files exist before running main.py:

- data/train/master_train.parquet  
- data/test/master_test.parquet  
- data/smry_train.csv  

- feature_data/tf_train_loaded.parquet  
- feature_data/tf_test_loaded.parquet  

- feature_data/route_train_minimal.parquet  
- feature_data/route_test_minimal.parquet  

---

## Runtime Expectations

Approximate runtime for full pipeline:

- compile.py: 2–5 minutes  
- region_identifier.py: 5–10 minutes  
- is_loaded.py: 10–20 minutes  
- route_id.py: 5–10 minutes  
- main.py: 10–15 minutes  

Total: approximately 30–60 minutes

---

## Notes

- The pipeline is sequential and stateful; intermediate outputs are required.
- File paths must remain consistent across scripts.
- Some scripts assume pre-existing directories; ensure folder structure is created beforehand.
- The system is not fully modular and does not support partial execution without required artifacts.

---

## Output Format

Final output file:

catboost_final.csv

Format:

id, fuel_used

---

## Summary

This pipeline combines spatial analysis, time-series processing, and machine learning to predict fuel consumption at the shift level. The system relies on carefully engineered features derived from telemetry and geospatial data, and uses CatBoost for final prediction.

