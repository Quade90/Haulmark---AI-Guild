"""
Construct is_loaded status for each telemetry record by analyzing spatial and temporal patterns 
in the telemetry data in conjunction with the provided region maps.
"""

from shapely.ops import unary_union
import os
import glob
import pandas as pd
import geopandas as gpd

print("\nDetermining Load Status for Telemetry")

# Load all .gpkg files from region_maps and telemetry files
input_path = 'data'
input_path_train = 'data/train'
input_path_test = 'data/test'
input_path_region_maps_test = 'region_maps/test'
input_path_region_maps_train = 'region_maps/train'

telemetry_files_train = [
    f for f in glob.glob(f"{input_path_train}/*.parquet")
    if "master_train" not in os.path.basename(f)
    and "master_test" not in os.path.basename(f)
]

telemetry_files_test = [
    f for f in glob.glob(f"{input_path_test}/*.parquet")
    if "master_train" not in os.path.basename(f)
    and "master_test" not in os.path.basename(f)
]

print(f"Telemetry files found: {len(telemetry_files_train)}")

tf_train = pd.DataFrame()
tf_test = pd.DataFrame()

# -------------------------
# TRAIN LOOP
# -------------------------
for t_file in telemetry_files_train:
    print(f"Processing telemetry file: {t_file}")

    base_name = os.path.basename(t_file).replace('.parquet', '')

    region_file_mine1 = f"{input_path_region_maps_train}/{base_name}_mine001_zones.gpkg"
    region_file_mine2 = f"{input_path_region_maps_train}/{base_name}_mine002_zones.gpkg"

    region_maps = {}

    for mine_id, path in zip(['mine001', 'mine002'], [region_file_mine1, region_file_mine2]):
        if os.path.exists(path):
            print(f"Loading region map: {path}")
            try:
                ob = gpd.read_file(path, layer="ob_dumps")
                mineral = gpd.read_file(path, layer="mineral_stock")
                loading = gpd.read_file(path, layer="loading_zones")

                region_maps[mine_id] = {
                    "ob": unary_union(ob.geometry),
                    "mineral": unary_union(mineral.geometry),
                    "loading": unary_union(loading.geometry),
                    "crs": ob.crs
                }
            except Exception as e:
                print(f"Error loading {path}: {e}")
        else:
            print(f"Region file not found: {path}")

    df = pd.read_parquet(t_file)
    df = df[df['vehicle'].str.startswith('Dump', na=False)].copy()
    print(f"Telemetry data loaded: {len(df)} records")

    df = df.sort_values(['vehicle', 'ts'])

    ENGINE_START_VOLT = 26.5

    df['is_engine_on'] = (
        (df['external_voltage'] >= ENGINE_START_VOLT) | 
        ((df['speed'] > 0.5) & (df['ignition'] == 1))
    ).astype(int)

    df['dt'] = df.groupby('vehicle')['ts'].diff().dt.total_seconds().fillna(0)
    df.loc[df['dt'] < 0, 'dt'] = 5

    cond = (
        (df['speed'] < 1) &
        (df['disthav'] < 2) &
        (df['ignition'] == 1)
    )

    df['dwell'] = (
        df['dt']
        .where(cond, 0)
        .groupby([
            df['vehicle'],
            (cond != cond.groupby(df['vehicle']).shift()).cumsum()
        ])
        .cumsum()
    )

    df.loc[~cond, 'dwell'] = 0
    print(f"Telemetry data processed: {len(df)} records with dwell times calculated")

    gdf_points = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df['longitude'], df['latitude']),
        crs="EPSG:4326"
    )

    df['is_loaded'] = 0

    segment_id = (
        cond != cond.groupby(df['vehicle']).shift()
    ).cumsum()

    df['_segment'] = segment_id

    segment_max_dwell = df.groupby(['vehicle', '_segment'])['dwell'].transform('max')

    valid_segment = (segment_max_dwell >= 120) & (segment_max_dwell <= 300)

    for mine_id, zone in region_maps.items():
        zone = region_maps[mine_id]
        pts_proj = gdf_points.to_crs(zone['crs'])

        zone_union = unary_union([zone['ob'], zone['mineral'], zone['loading']])
        minx, miny, maxx, maxy = zone_union.bounds

        pts_mine = pts_proj.cx[minx:maxx, miny:maxy]

        inside_loading = pts_mine.geometry.within(zone['loading'])

        valid_idx = pts_mine.index[inside_loading]
        df.loc[valid_idx[valid_segment.loc[valid_idx]], 'is_loaded'] = 1

    dump_segment = (segment_max_dwell >= 60) & (segment_max_dwell <= 180)

    dump_mask = pd.Series(False, index=df.index)

    for mine_id, zone in region_maps.items():
        pts_proj = gdf_points.to_crs(zone['crs'])

        zone_union = unary_union([zone['ob'], zone['mineral'], zone['loading']])
        minx, miny, maxx, maxy = zone_union.bounds

        pts_mine = pts_proj.cx[minx:maxx, miny:maxy]

        inside_ob = pts_mine.geometry.within(zone['ob'])
        inside_mineral = pts_mine.geometry.within(zone['mineral'])

        dump_mask.loc[pts_mine.index] |= (inside_ob & dump_segment.loc[pts_mine.index])
        dump_mask.loc[pts_mine.index] |= ((~inside_ob) & inside_mineral & dump_segment.loc[pts_mine.index])

    df['load_event'] = df['is_loaded']
    df['is_loaded'] = 0

    for vehicle, group_idx in df.groupby('vehicle').groups.items():
        state = 0
        for i in group_idx:
            if dump_mask.loc[i]:
                state = 0
            elif df.at[i, 'load_event'] == 1:
                state = 1
            df.at[i, 'is_loaded'] = state

    df.drop(columns=['_segment', 'load_event'], inplace=True)

    df['load_type'] = 'empty'

    for vehicle, group in df.groupby('vehicle'):

        current_segment_idx = []

        for i in group.index:

            if df.at[i, 'is_loaded'] == 1:
                current_segment_idx.append(i)

            if dump_mask.loc[i] and len(current_segment_idx) > 0:

                dump_type = 'empty'

                for mine_id, zone in region_maps.items():
                    zone = region_maps[mine_id]
                    pt = gdf_points.loc[[i]].to_crs(zone['crs'])

                    if pt.geometry.iloc[0].within(zone['ob']):
                        dump_type = 'ob_dump'
                        break

                    elif pt.geometry.iloc[0].within(zone['mineral']):
                        dump_type = 'mineral_stock'
                        break

                df.loc[current_segment_idx, 'load_type'] = dump_type
                current_segment_idx = []

            if df.at[i, 'is_loaded'] == 0:
                current_segment_idx = []

    tf_train = pd.concat([tf_train, df], ignore_index=True)


# -------------------------
# TEST LOOP
# -------------------------
for t_file in telemetry_files_test:
    print(f"Processing telemetry file: {t_file}")

    base_name = os.path.basename(t_file).replace('.parquet', '')

    region_file_mine1 = f"{input_path_region_maps_test}/{base_name}_mine001_zones.gpkg"
    region_file_mine2 = f"{input_path_region_maps_test}/{base_name}_mine002_zones.gpkg"

    region_maps = {}

    for mine_id, path in zip(['mine001', 'mine002'], [region_file_mine1, region_file_mine2]):
        if os.path.exists(path):
            print(f"Loading region map: {path}")
            try:
                ob = gpd.read_file(path, layer="ob_dumps")
                mineral = gpd.read_file(path, layer="mineral_stock")
                loading = gpd.read_file(path, layer="loading_zones")

                region_maps[mine_id] = {
                    "ob": unary_union(ob.geometry),
                    "mineral": unary_union(mineral.geometry),
                    "loading": unary_union(loading.geometry),
                    "crs": ob.crs
                }
            except Exception as e:
                print(f"Error loading {path}: {e}")
        else:
            print(f"Region file not found: {path}")

    df = pd.read_parquet(t_file)
    df = df[df['vehicle'].str.startswith('Dump', na=False)].copy()

    df = df.sort_values(['vehicle', 'ts'])

    df['is_engine_on'] = (
        (df['external_voltage'] >= ENGINE_START_VOLT) | 
        ((df['speed'] > 0.5) & (df['ignition'] == 1))
    ).astype(int)

    df['dt'] = df.groupby('vehicle')['ts'].diff().dt.total_seconds().fillna(0)
    df.loc[df['dt'] < 0, 'dt'] = 5

    cond = (
        (df['speed'] < 1) &
        (df['disthav'] < 2) &
        (df['ignition'] == 1)
    )

    df['dwell'] = (
        df['dt']
        .where(cond, 0)
        .groupby([
            df['vehicle'],
            (cond != cond.groupby(df['vehicle']).shift()).cumsum()
        ])
        .cumsum()
    )

    df.loc[~cond, 'dwell'] = 0

    gdf_points = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df['longitude'], df['latitude']),
        crs="EPSG:4326"
    )

    df['is_loaded'] = 0

    segment_id = (
        cond != cond.groupby(df['vehicle']).shift()
    ).cumsum()

    df['_segment'] = segment_id

    segment_max_dwell = df.groupby(['vehicle', '_segment'])['dwell'].transform('max')

    valid_segment = (segment_max_dwell >= 120) & (segment_max_dwell <= 300)

    for mine_id, zone in region_maps.items():
        pts_proj = gdf_points.to_crs(zone['crs'])

        zone_union = unary_union([zone['ob'], zone['mineral'], zone['loading']])
        minx, miny, maxx, maxy = zone_union.bounds

        pts_mine = pts_proj.cx[minx:maxx, miny:maxy]

        inside_loading = pts_mine.geometry.within(zone['loading'])

        valid_idx = pts_mine.index[inside_loading]
        df.loc[valid_idx[valid_segment.loc[valid_idx]], 'is_loaded'] = 1

    dump_segment = (segment_max_dwell >= 60) & (segment_max_dwell <= 180)

    dump_mask = pd.Series(False, index=df.index)

    for mine_id, zone in region_maps.items():
        zone = region_maps[mine_id]
        pts_proj = gdf_points.to_crs(zone['crs'])

        zone_union = unary_union([zone['ob'], zone['mineral'], zone['loading']])
        minx, miny, maxx, maxy = zone_union.bounds

        pts_mine = pts_proj.cx[minx:maxx, miny:maxy]

        inside_ob = pts_mine.geometry.within(zone['ob'])
        inside_mineral = pts_mine.geometry.within(zone['mineral'])

        dump_mask.loc[pts_mine.index] |= (inside_ob & dump_segment.loc[pts_mine.index])
        dump_mask.loc[pts_mine.index] |= ((~inside_ob) & inside_mineral & dump_segment.loc[pts_mine.index])

    df['load_event'] = df['is_loaded']
    df['is_loaded'] = 0

    for vehicle, group_idx in df.groupby('vehicle').groups.items():
        state = 0
        for i in group_idx:
            if dump_mask.loc[i]:
                state = 0
            elif df.at[i, 'load_event'] == 1:
                state = 1
            df.at[i, 'is_loaded'] = state

    df.drop(columns=['_segment', 'load_event'], inplace=True)

    df['load_type'] = 'empty'

    for vehicle, group in df.groupby('vehicle'):

        current_segment_idx = []

        for i in group.index:

            if df.at[i, 'is_loaded'] == 1:
                current_segment_idx.append(i)

            if dump_mask.loc[i] and len(current_segment_idx) > 0:

                dump_type = 'empty'

                for mine_id, zone in region_maps.items():
                    zone = region_maps[mine_id]
                    pt = gdf_points.loc[[i]].to_crs(zone['crs'])

                    if pt.geometry.iloc[0].within(zone['ob']):
                        dump_type = 'ob_dump'
                        break

                    elif pt.geometry.iloc[0].within(zone['mineral']):
                        dump_type = 'mineral_stock'
                        break

                df.loc[current_segment_idx, 'load_type'] = dump_type
                current_segment_idx = []

            if df.at[i, 'is_loaded'] == 0:
                current_segment_idx = []

    tf_test = pd.concat([tf_test, df], ignore_index=True)

os.makedirs('feature_data', exist_ok=True)

tf_test[['ts', 'vehicle', 'is_loaded', 'load_type']].to_parquet('feature_data/tfs_test_loaded.parquet', engine='pyarrow')
tf_train[['ts', 'vehicle', 'is_loaded', 'load_type']].to_parquet('feature_data/tfs_train_loaded.parquet', engine='pyarrow')

tf_train = tf_train.sort_values(['vehicle', 'ts']).reset_index(drop=True)
tf_test  = tf_test.sort_values(['vehicle', 'ts']).reset_index(drop=True)

print("Saved processed telemetry with load status")

print("Training columns:", tf_train.columns)
print("Test columns:", tf_test.columns)