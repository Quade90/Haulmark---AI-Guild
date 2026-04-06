"""
Classify regions into haul roads, OB dumps, mineral stockpiles, and loading zones using a unified approach that combines spatial 
clustering of low-speed points with map-based logic for dump classification. This involves:
1. Identifying low-speed, stationary points as potential loading zones.
2. Identifying dump events using dump switch signals and map layers and clustering them to find dump locations.
3. Classifying dump clusters as OB or mineral based on proximity to known OB and mineral areas from the region maps.
"""

import os
import glob
import pandas as pd
import geopandas as gpd
from shapely.geometry import box
from shapely.ops import unary_union
import fiona

print("\nUnified Region Builder")

# Load telemetry
train_path = "data/train"
test_path  = "data/test"

out_train = "region_maps/train"
out_test  = "region_maps/test"

os.makedirs(out_train, exist_ok=True)
os.makedirs(out_test, exist_ok=True)

# Helper function to get files
def get_files(path):
    return [
        f for f in glob.glob(f"{path}/*.parquet")
        if "master_train" not in f and "master_test" not in f
    ]

train_files = get_files(train_path)
test_files  = get_files(test_path)

# Load base maps
gpkg_files = glob.glob("data/*.gpkg")

gdfs = []
valid_files = []

for f in gpkg_files:
    try:
        layers = fiona.listlayers(f)
        if "haul_road" in layers:
            gdfs.append(gpd.read_file(f, layer="haul_road"))
            valid_files.append(f)
    except:
        continue

# Load master train for dump events
master = pd.read_parquet("data/train/master_train.parquet")
master['ts'] = pd.to_datetime(master['ts'])

master = master[
    (master['ts'] >= pd.Timestamp("2026-03-01", tz="Asia/Kolkata")) &
    (master['vehicle'].str.startswith("Dump", na=False))
].copy()

master['dump_signal'] = master['analog_input_1'] >= 2

master['dump_group'] = (
    master['dump_signal'] &
    (~master['dump_signal'].shift(1).fillna(False))
).cumsum()

dump_events = (
    master[master['dump_signal']]
    .groupby(['vehicle','dump_group'])
    .first()
    .reset_index()
)

gdf_dump = gpd.GeoDataFrame(
    dump_events,
    geometry=gpd.points_from_xy(dump_events.longitude, dump_events.latitude),
    crs="EPSG:4326"
)

print("Dump events (March):", len(gdf_dump))

# Main processing function
def process(file_list, out_path):

    for t_file in file_list:

        print(f"\nProcessing {t_file}")
        df = pd.read_parquet(t_file)

        # Loading zones
        df_exc = df[df['vehicle'].str.startswith(('Exc','WHL'), na=False)]

        pts = df_exc[
            (df_exc['speed'] < 1) &
            (df_exc['ignition'] == 0)
        ][['latitude','longitude','altitude']]

        gdf_pts = gpd.GeoDataFrame(
            pts,
            geometry=gpd.points_from_xy(pts.longitude, pts.latitude),
            crs="EPSG:4326"
        )

        # Mine specific processing
        for i, mine in enumerate(gdfs):

            mine_id = f"mine{(i+1):03d}"
            map_file = valid_files[i]

            layers = fiona.listlayers(map_file)

            ob_layer  = next((l for l in layers if "dump" in l.lower()), None)
            min_layer = next((l for l in layers if "mineral" in l.lower()), None)

            if not ob_layer or not min_layer:
                continue

            ob = gpd.read_file(map_file, layer=ob_layer).to_crs(mine.crs)
            mineral = gpd.read_file(map_file, layer=min_layer).to_crs(mine.crs)

            pts_local = gdf_pts.to_crs(mine.crs)

            minx, miny, maxx, maxy = mine.total_bounds
            pts_local = pts_local.cx[minx:maxx, miny:maxy]

            if len(pts_local) == 0:
                continue

            # Loading clusters
            pts_local['x'] = pts_local.geometry.x // 10
            pts_local['y'] = pts_local.geometry.y // 10

            clusters = (
                pts_local.groupby(['x','y'])
                .size()
                .reset_index(name='count')
            )

            clusters = clusters[clusters['count'] > 0.0003 * len(pts_local)]

            if len(clusters) == 0:
                continue

            clusters['geometry'] = clusters.apply(
                lambda r: box(r['x']*10, r['y']*10, (r['x']+1)*10, (r['y']+1)*10),
                axis=1
            )

            clusters = gpd.GeoDataFrame(clusters, geometry='geometry', crs=mine.crs)

            clusters['geometry'] = clusters.buffer(50)

            regions = (
                gpd.GeoDataFrame(clusters, geometry='geometry', crs=mine.crs)
                .dissolve()
                .explode(index_parts=False)
                .reset_index(drop=True)
            )

            # Dump clusters
            if mine_id == "mine001":

                print("Mine001 → dump switch logic")

                pts_dump = gdf_dump.to_crs(mine.crs)
                pts_dump = pts_dump.cx[minx:maxx, miny:maxy]

                if len(pts_dump) > 0:

                    pts_dump['x'] = pts_dump.geometry.x // 20
                    pts_dump['y'] = pts_dump.geometry.y // 20

                    dclust = (
                        pts_dump.groupby(['x','y'])
                        .size()
                        .reset_index(name='count')
                    )

                    dclust = dclust[dclust['count'] > 0.0002 * len(pts_dump)]

                    dclust['geometry'] = dclust.apply(
                        lambda r: box(r['x']*20, r['y']*20, (r['x']+1)*20, (r['y']+1)*20),
                        axis=1
                    )

                    dclust = gpd.GeoDataFrame(dclust, geometry='geometry', crs=mine.crs)
                    dclust['geometry'] = dclust.buffer(40)

                    dclust = (
                        gpd.GeoDataFrame(dclust, geometry='geometry', crs=mine.crs)
                        .dissolve()
                        .explode(index_parts=False)
                        .reset_index(drop=True)
                    )

                    labels = []
                    ob_union = unary_union(ob.geometry)
                    min_union = unary_union(mineral.geometry)

                    for geom in dclust.geometry:
                        if geom.distance(ob_union) < geom.distance(min_union):
                            labels.append("ob")
                        else:
                            labels.append("mineral")

                    dclust['type'] = labels

                    ob_blobs = dclust[dclust['type']=="ob"]
                    min_blobs = dclust[dclust['type']=="mineral"]

                else:
                    ob_blobs = gpd.GeoDataFrame(geometry=[], crs=mine.crs)
                    min_blobs = gpd.GeoDataFrame(geometry=[], crs=mine.crs)

            else:

                print("Mine002 → map-based logic")

                ob_blobs = gpd.GeoDataFrame(
                    geometry=[unary_union(ob.geometry)],
                    crs=mine.crs
                ).buffer(30)

                min_blobs = gpd.GeoDataFrame(
                    geometry=[unary_union(mineral.geometry)],
                    crs=mine.crs
                ).buffer(30)

            # Save outputs
            out_file = f"{out_path}/{os.path.basename(t_file).replace('.parquet','')}_{mine_id}_zones.gpkg"

            if os.path.exists(out_file):
                os.remove(out_file)

            ob_blobs.to_file(out_file, layer="ob_dumps", driver="GPKG")
            min_blobs.to_file(out_file, layer="mineral_stock", driver="GPKG")
            regions.to_file(out_file, layer="loading_zones", driver="GPKG")
            mine.to_file(out_file, layer="haul_roads", driver="GPKG")

            print("Saved →", out_file)

# Run
process(train_files, out_train)
process(test_files, out_test)