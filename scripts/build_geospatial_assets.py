"""Build the offline Assam DEM and routable road layers used by the dashboard.

Inputs are the public Copernicus GLO-90 tiles and an Assam OpenStreetMap PBF.
The script is intentionally separate from app startup so the dashboard stays offline-capable.
"""
from __future__ import annotations

import json
import gzip
from collections import Counter
from pathlib import Path

import osmium
import rasterio
from rasterio.features import geometry_mask
from rasterio.merge import merge
from shapely.geometry import shape, mapping
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[1]
PBF_PATH = ROOT / "data/raw/assam_osm.pbf"
BOUNDARY_PATH = ROOT / "data/raw/assam_boundary.geojson"
DEM_TILE_DIR = ROOT / "data/raw/terrain/copernicus_glo90"
DEM_OUTPUT = ROOT / "data/processed/assam_statewide_dem.tif"
ROADS_OUTPUT = ROOT / "data/processed/assam_osm_roads.geojson.gz"

DRIVABLE_HIGHWAYS = {
    "motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link",
    "secondary", "secondary_link", "tertiary", "tertiary_link", "unclassified",
    "residential", "living_street", "service", "road", "track", "ferry",
}
EXCLUDED_ACCESS = {"no", "private"}


def load_assam_boundary():
    doc = json.loads(BOUNDARY_PATH.read_text(encoding="utf-8"))
    return unary_union([shape(f["geometry"]) for f in doc["features"] if f.get("geometry")])


def build_dem(boundary):
    """Mosaic available 90 m tiles, crop to Assam, and mark outside cells NoData."""
    tile_paths = sorted(DEM_TILE_DIR.glob("*.tif"))
    if not tile_paths:
        raise FileNotFoundError(f"No Copernicus tiles found in {DEM_TILE_DIR}")
    sources = [rasterio.open(p) for p in tile_paths]
    try:
        data, transform = merge(
            sources,
            bounds=boundary.bounds,
            nodata=-9999.0,
            dtype="float32",
            method="first",
        )
        data = data[0]
        inside = geometry_mask(
            [mapping(boundary)],
            out_shape=data.shape,
            transform=transform,
            invert=True,
            all_touched=False,
        )
        data[~inside] = -9999.0
        # Treat any source voids as NoData rather than inventing elevations.
        data[~(data > -1000.0)] = -9999.0
        profile = {
            "driver": "GTiff", "height": data.shape[0], "width": data.shape[1],
            "count": 1, "dtype": "float32", "crs": "EPSG:4326",
            "transform": transform, "nodata": -9999.0,
            "compress": "deflate", "predictor": 3, "zlevel": 6,
            "tiled": True, "blockxsize": 256, "blockysize": 256,
        }
        DEM_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(DEM_OUTPUT, "w", **profile) as dst:
            dst.write(data, 1)
            dst.update_tags(
                source="Copernicus DEM GLO-90 (2021 release)",
                license="Copernicus DEM terms; see README.md",
                boundary="OpenStreetMap administrative boundary for Assam",
            )
    finally:
        for src in sources:
            src.close()
    print(f"Wrote {DEM_OUTPUT} ({data.shape[1]} x {data.shape[0]})")


def is_drivable(way):
    highway = way.tags.get("highway")
    route = way.tags.get("route")
    access = way.tags.get("motor_vehicle") or way.tags.get("vehicle") or way.tags.get("access")
    return (
        (highway in DRIVABLE_HIGHWAYS or route == "ferry")
        and access not in EXCLUDED_ACCESS
        and way.tags.get("area") != "yes"
    )


class JunctionCounter(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.counts = Counter()
        self.way_count = 0

    def way(self, way):
        if not is_drivable(way):
            return
        self.way_count += 1
        for node in way.nodes:
            self.counts[node.ref] += 1


class RoadWriter(osmium.SimpleHandler):
    def __init__(self, junction_counts, output_path):
        super().__init__()
        self.junction_counts = junction_counts
        self.output_path = output_path
        self.count = 0
        self.first_feature = True

    def way(self, way):
        if not is_drivable(way):
            return
        coords = []
        for node in way.nodes:
            if not node.location.valid():
                continue
            coords.append((node.ref, [node.location.lon, node.location.lat]))
        if len(coords) < 2:
            return

        # Keep each actual road geometry intact between intersections while creating
        # graph edges that meet exactly at shared OSM junction nodes.
        cuts = [0]
        cuts.extend(i for i in range(1, len(coords) - 1) if self.junction_counts[coords[i][0]] > 1)
        cuts.append(len(coords) - 1)
        tags = way.tags
        highway = tags.get("highway") or "ferry"
        name = tags.get("name") or tags.get("ref") or f"Unnamed {highway} road"
        oneway_value = tags.get("oneway", "").lower()
        oneway = oneway_value in {"yes", "1", "true", "-1"}
        if tags.get("junction") == "roundabout":
            oneway = True
        properties = {
            "id": str(way.id), "name": name, "ref": tags.get("ref", ""),
            "highway_type": highway, "oneway": oneway,
            "reverse_oneway": oneway_value == "-1",
            "is_bridge": tags.get("bridge", "no") not in {"", "no"},
            "is_ferry": tags.get("route") == "ferry" or highway == "ferry",
            "surface": tags.get("surface", ""), "maxspeed": tags.get("maxspeed", ""),
        }
        for start, end in zip(cuts, cuts[1:]):
            segment = coords[start : end + 1]
            if len(segment) < 2:
                continue
            feature = {
                "type": "Feature",
                "properties": properties,
                "geometry": {"type": "LineString", "coordinates": [p for _, p in segment]},
            }
            if not self.first_feature:
                self.output_path.write(",\n")
            self.output_path.write(json.dumps(feature, separators=(",", ":")))
            self.first_feature = False
            self.count += 1


def build_roads():
    if not PBF_PATH.exists():
        raise FileNotFoundError(f"OpenStreetMap extract not found at {PBF_PATH}")
    ROADS_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    counter = JunctionCounter()
    counter.apply_file(str(PBF_PATH), locations=False, idx="flex_mem")
    print(f"Found {counter.way_count:,} drivable OSM ways; writing intersection-to-intersection geometry")
    writer = RoadWriter(counter.counts, gzip.open(ROADS_OUTPUT, "wt", encoding="utf-8", compresslevel=6))
    try:
        writer.output_path.write('{"type":"FeatureCollection","name":"Assam OpenStreetMap roads","features":[\n')
        writer.apply_file(str(PBF_PATH), locations=True, idx="flex_mem")
        writer.output_path.write('\n]}\n')
    finally:
        writer.output_path.close()
    print(f"Wrote {writer.count:,} real road segments to {ROADS_OUTPUT}")


def main():
    boundary = load_assam_boundary()
    build_dem(boundary)
    build_roads()


if __name__ == "__main__":
    main()
