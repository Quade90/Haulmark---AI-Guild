"""
Determine route IDs and assign route templates based on spatial and temporal patterns in the telemetry data. This involves:
1. Loading master telemetry data and is_loaded status.
2. Assigning route IDs based on transitions in is_loaded status.
3. Assigning route templates based on spatial location of the route segments.
"""

from __future__ import annotations
import os
import glob
import pandas as pd
import geopandas as gpd
from shapely.ops import unary_union

print("\nRoute ID and Template Assignment")

# Load region maps and telemetry
TRAIN_MASTER_PATH = "data/train/master_train.parquet"
TEST_MASTER_PATH = "data/test/master_test.parquet"

TRAIN_LOADED_PATH = "feature_data/tf_train_loaded.parquet"
TEST_LOADED_PATH = "feature_data/tf_test_loaded.parquet"

OUTPUT_TRAIN_PATH = "feature_data/route_train_minimal.parquet"
OUTPUT_TEST_PATH = "feature_data/route_test_minimal.parquet"

os.makedirs("feature_data", exist_ok=True)

TZ = "Asia/Kolkata"

# Time Handling
def ensure_ist(df: pd.DataFrame):
    df["ts"] = pd.to_datetime(df["ts"], errors="coerce")

    if df["ts"].dt.tz is None:
        df["ts"] = df["ts"].dt.tz_localize("UTC")

    df["ts"] = df["ts"].dt.tz_convert(TZ)
    return df

# Load region maps
def load_region_maps():

    region_maps = {}

    files = glob.glob("region_maps/train/*.gpkg")

    for f in files:

        name = os.path.basename(f)

        if "mine001" in name:
            mine = "mine001"
        elif "mine002" in name:
            mine = "mine002"
        else:
            continue

        ob = gpd.read_file(f, layer="ob_dumps")
        mineral = gpd.read_file(f, layer="mineral_stock")

        region_maps[mine] = {
            "ob": unary_union(ob.geometry),
            "mineral": unary_union(mineral.geometry),
            "crs": ob.crs
        }

    return region_maps

# Load and merge master + loaded data
def load_and_merge(master_path, loaded_path):

    master = pd.read_parquet(master_path)
    loaded = pd.read_parquet(loaded_path)[["vehicle", "ts", "is_loaded"]]

    master = ensure_ist(master)
    loaded = ensure_ist(loaded)

    master = master.sort_values(["vehicle", "ts"])
    loaded = loaded.sort_values(["vehicle", "ts"])

    df = master.merge(loaded, on=["vehicle", "ts"], how="left")

    return df

# Route ID Assignment (State Machine)
def assign_route_id(df):

    df = df.sort_values(["vehicle", "ts"])

    df["route_id"] = pd.NA
    df["route_type"] = pd.NA

    for vehicle, idxs in df.groupby("vehicle").groups.items():

        idxs = list(idxs)
        route_counter = 0

        segment = [idxs[0]]
        prev = df.at[idxs[0], "is_loaded"]

        for i in idxs[1:]:

            curr = df.at[i, "is_loaded"]
            segment.append(i)

            if curr != prev:

                route_counter += 1

                if prev == 1 and curr == 0:
                    rtype = "load_to_dump"
                elif prev == 0 and curr == 1:
                    rtype = "dump_to_load"
                else:
                    rtype = "unknown"

                rid = f"{vehicle}_{route_counter}"

                df.loc[segment[:-1], "route_id"] = rid
                df.loc[segment[:-1], "route_type"] = rtype

                segment = [i]
                prev = curr

    return df

# Route Template Assignment (Spatial + Rule-Based)
def assign_route_template(df):

    region_maps = load_region_maps()

    df_small = df[
        ["route_id", "route_type", "vehicle", "ts", "latitude", "longitude", "mine_anon"]
    ].copy()

    gdf = gpd.GeoDataFrame(
        df_small,
        geometry=gpd.points_from_xy(df_small["longitude"], df_small["latitude"]),
        crs="EPSG:4326"
    )

    route_summary = []

    for rid, group in gdf.groupby("route_id"):

        if pd.isna(rid):
            continue

        group = group.sort_values("ts")
        route_type = group["route_type"].iloc[0]
        mine = group["mine_anon"].iloc[0]

        if mine not in region_maps:
            route_summary.append((rid, "empty"))
            continue

        region = region_maps[mine]
        group = group.to_crs(region["crs"])

        group["in_ob"] = group.geometry.within(region["ob"])
        group["in_min"] = group.geometry.within(region["mineral"])

        hits = group[group["in_ob"] | group["in_min"]]

        template = "empty"

        if len(hits) > 0:

            if route_type == "load_to_dump":
                row = hits.iloc[-1]

                if row["in_ob"]:
                    template = "loading_to_ob_dump"
                elif row["in_min"]:
                    template = "loading_to_mineral_stock"

            elif route_type == "dump_to_load":
                row = hits.iloc[0]

                if row["in_ob"]:
                    template = "ob_dump_to_loading"
                elif row["in_min"]:
                    template = "mineral_stock_to_loading"

        route_summary.append((rid, template))

    route_map = pd.DataFrame(route_summary, columns=["route_id", "route_template"])

    df = df.merge(route_map, on="route_id", how="left")

    return df

# Route Group Assignment (Heuristic)
def assign_route_group(df):

    GRID_SIZE = 0.003

    route_groups = []

    for rid, group in df.groupby("route_id"):

        if pd.isna(rid):
            continue

        group = group.sort_values("ts")

        route_type = group["route_type"].iloc[0]
        template = group["route_template"].iloc[0]
        mine = group["mine_anon"].iloc[0]

        if group.iloc[0]["is_loaded"] == 1:
            start_zone = "loading"
        else:
            start_zone = "dump"

        end_lat = group.iloc[-1]["latitude"]
        end_lon = group.iloc[-1]["longitude"]

        end_lat_bin = int(end_lat / GRID_SIZE)
        end_lon_bin = int(end_lon / GRID_SIZE)

        route_group = (
            f"{mine}_{template}_{route_type}_"
            f"{start_zone}_"
            f"{end_lat_bin}_{end_lon_bin}"
        )

        route_groups.append({
            "route_id": rid,
            "route_group": route_group
        })

    rg = pd.DataFrame(route_groups)

    df = df.merge(rg, on="route_id", how="left")

    return df

# Process pipeline
def process(master_path, loaded_path, output_path):

    df = load_and_merge(master_path, loaded_path)

    df = df[df["is_loaded"].notna()]
    df["is_loaded"] = df["is_loaded"].astype("int8")

    df = assign_route_id(df)
    df = assign_route_template(df)
    df = assign_route_group(df)
    df = df[['vehicle', 'ts', 'route_id', 'route_type', 'route_template', 'route_group']]

    df.to_parquet(output_path, index=False)

    print("\nSaved:", output_path)
    print("Route templates:\n")
    print(df["route_template"].value_counts())

    print("\nUnique route groups:", df["route_group"].nunique())

    return df


# Run
if __name__ == "__main__":

    if os.path.exists(TRAIN_MASTER_PATH):
        process(TRAIN_MASTER_PATH, TRAIN_LOADED_PATH, OUTPUT_TRAIN_PATH)
        print(len(process(TRAIN_MASTER_PATH, TRAIN_LOADED_PATH, OUTPUT_TRAIN_PATH)))

    if os.path.exists(TEST_MASTER_PATH):
        process(TEST_MASTER_PATH, TEST_LOADED_PATH, OUTPUT_TEST_PATH)
        print(len(process(TEST_MASTER_PATH, TEST_LOADED_PATH, OUTPUT_TEST_PATH)))