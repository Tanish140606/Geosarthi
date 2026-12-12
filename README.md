# Assam Flood Scenario Simulator and Evacuation Planner

A Streamlit-based, interactive geospatial prototype for exploring simplified flood scenarios across Assam, India. The dashboard combines a resampled elevation model, configured river paths, weather inputs, OpenStreetMap road geometry, and a list of designated shelters. It estimates flood exposure for a selected scenario, assesses potentially affected roads and shelters, and displays road-network routes to reachable shelters.

> **Important:** This is an educational decision-support prototype. Its flood depths and routes are generated from simplified rules and mapped data. They are not official forecasts, observed water levels, verified road conditions, or emergency-service instructions. Do not use the app to make real emergency decisions. Follow local authorities and emergency services.

## Contents

- [Project overview](#project-overview)
- [Features](#features)
- [Dashboard screenshots](#dashboard-screenshots)
- [How to run](#how-to-run)
- [Using the dashboard](#using-the-dashboard)
- [How the scenario model works](#how-the-scenario-model-works)
- [Road safety, shelters, and routing](#road-safety-shelters-and-routing)
- [Data and asset preparation](#data-and-asset-preparation)
- [Configuration](#configuration)
- [Project structure](#project-structure)
- [Tests](#tests)
- [Limitations](#limitations)
- [Data sources and attribution](#data-sources-and-attribution)
- [Troubleshooting](#troubleshooting)

## Project overview

The app lets a user choose a location in Assam and adjust rainfall, temperature, relative humidity, and wind speed. It compares the selected scenario with the weather values shown as current conditions, estimates flood depth and risk on a statewide terrain grid, assesses roads and shelters, and displays a recommended reachable shelter route where one is found.

The flood calculation is **rule-based**, not machine learning. It does not train a model or learn patterns from historical flood events. It applies fixed formulas to terrain, distance from configured river centerlines, and scenario inputs. The road graph then uses weighted shortest-path routing to assess shelter access.

## Features

- Current weather lookup through the Open-Meteo API, with configured regional fallback values when the request fails.
- Scenario controls for rainfall, temperature, relative humidity, and wind speed.
- Statewide elevation grid resampled to 160 rows by 220 columns for interactive calculations.
- Estimated overland water depth, cell risk scores, and statewide summary metrics.
- Interactive Folium map with flood overlay, roads, bridges, shelters, and a recommended route.
- Hover inspection of estimated flood depth and risk at the map cursor. The lookup runs in the browser against the active scenario grid.
- Click-to-select map location, local terrain and flood inspection, shelter reachability, and route estimates.
- Dark navy and slate dashboard styling with high-contrast teal controls.
- Caching for terrain, scenario calculations, road analysis, routes, weather responses, and shared backend services to reduce repeated work.

## Dashboard screenshots

These screenshots show the main dashboard and its map, analytics, and shelter views.

### Dashboard overview

![Dashboard overview](https://raw.githubusercontent.com/Tanish140606/Geosarthi/main/images/WhatsApp%20Image%202026-12-12%20at%204.09.43%20PM.jpeg)

### Flood map

| Satellite basemap | Topographic basemap |
| --- | --- |
| ![Flood map over satellite imagery, showing the inundation layer and shelter markers](https://raw.githubusercontent.com/Tanish140606/Geosarthi/main/images/Screenshot%202026-12-12%20173014.png) | ![Flood map over a topographic basemap, showing the inundation layer and shelter markers](https://raw.githubusercontent.com/Tanish140606/Geosarthi/main/images/Screenshot%202026-12-12%20173024.png) |

### Analytics and shelter directory

| Impact analytics | Shelter directory |
| --- | --- |
| ![Impact analytics with road safety, shelter reachability, and rainfall sensitivity charts](https://raw.githubusercontent.com/Tanish140606/Geosarthi/main/images/WhatsApp%20Image%202026-12-12%20at%204.13.28%20PM.jpeg) | ![Shelter directory with search, reachability filters, and route details](https://raw.githubusercontent.com/Tanish140606/Geosarthi/main/images/WhatsApp%20Image%202026-12-12%20at%204.14.46%20PM.jpeg) |

### Additional dashboard views

![Additional dashboard view](https://raw.githubusercontent.com/Tanish140606/Geosarthi/main/images/773a57a5-9d20-4c27-b422-13308312e1bb.jpg)

![Additional dashboard view](https://raw.githubusercontent.com/Tanish140606/Geosarthi/main/images/Screenshot%202026-12-12%20173014.png)

![Additional dashboard view](https://raw.githubusercontent.com/Tanish140606/Geosarthi/main/images/WhatsApp%20Image%202026-12-12%20at%205.37.33%20PM.jpeg)

![Additional dashboard view](https://raw.githubusercontent.com/Tanish140606/Geosarthi/main/images/WhatsApp%20Image%202026-12-12%20at%205.39.07%20PM.jpeg)

## How to run

Use Python 3.10 or newer. The project includes processed terrain and road assets under `data/processed/`; the dashboard expects those assets to be present.

### Install dependencies

From the project root, create and activate a virtual environment, then install the packages listed in `requirements.txt`:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

macOS or Linux:

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Start the dashboard

From the project root:

```bash
python -m streamlit run app.py
```

Streamlit prints a local address in the terminal, usually `http://localhost:8501`, and may open it in a browser automatically. To stop the app, press `Ctrl+C` in the terminal.

Alternatively, run the launcher:

```bash
python main.py
```

The launcher starts Streamlit on port 8501. If that port is already in use, stop the other process or launch Streamlit directly with a different port, for example `python -m streamlit run app.py --server.port 8502`.

### Network requirements

The processed DEM and road assets are read locally. Internet access is used for Open-Meteo weather requests and Esri basemap tiles. When weather access fails, the app displays its configured regional fallback. Without basemap access, the interactive map may not display its background tiles.

## Using the dashboard

1. Choose a district location from the location selector or enter latitude and longitude. A location can also be selected by clicking within the mapped Assam bounds.
2. Review the current conditions shown in the sidebar. Live weather is requested for the selected location rounded to two decimal places and cached for up to 15 minutes.
3. Adjust scenario rainfall, temperature, humidity, or wind speed. Each slider change reruns the dashboard and updates the scenario results automatically; there is no separate run button.
4. Use **Reset to current conditions** to request weather again and copy the returned values into the scenario sliders. If the weather service is unavailable, the configured fallback values are used.
5. Review statewide impact metrics and the selected-location inspector.
6. Use the map controls to show or hide flood depth, roads and bridges, shelters, and the recommended route. Hover over the map to inspect the active scenario's estimated depth and risk. Click a point in the mapped area to make it the selected location.
7. Review the recommended shelter, route distance, estimated travel time, and shelter directory below the map.

Changing the selected location does not automatically reset scenario sliders after they have been initialized. Use the reset button if the scenario should match weather at the new location.

## How the scenario model works

### Inputs and comparison

The app creates two sets of inputs:

- **Current case:** precipitation, temperature, humidity, and wind returned by Open-Meteo or its fallback.
- **Scenario case:** values currently held by the four sliders.

The app calculates both cases on the same terrain grid. The metrics show scenario values and, where applicable, the difference from the current case. Road, shelter, route, and map assessments use the **scenario case**.

Weather precipitation is passed to the simulator as a millimeter amount. The model does not attach a duration to it, accumulate earlier rainfall, or retain water from previous slider settings.

### Terrain and river reference

The elevation raster is read for the app's Assam extent and bilinearly resampled to a grid of 160 rows by 220 columns. Cells outside valid terrain data are masked. Each grid cell is assigned an estimated reference river elevation using fixed east-to-west formulas for the Brahmaputra valley and a separate formula for the Barak valley. The model calculates the cell's relative height above that reference.

Configured river centerlines are rasterized onto the grid. A distance transform estimates each cell's distance from those lines. The model uses distance both to determine whether a cell belongs to a baseline river channel and to reduce the effect of scenario surge farther from rivers.

### Rainfall and water-depth rules

The model starts with an effective-rain threshold of 40 mm:

```text
effective_rain = max(0, rainfall_mm - 40)
rain_fraction  = min(1, effective_rain / 260)
```

Consequently, rainfall at or below 40 mm produces no overland runoff in this implementation. The rainfall fraction reaches its cap at 300 mm of input rainfall; values above that do not increase the fraction further.

The model normalizes the other inputs and combines them with rainfall into an atmospheric-intensity factor:

```text
atmospheric_intensity =
    0.65 * rain_fraction
  + 0.15 * humidity_factor
  + 0.12 * wind_factor
  + 0.08 * temperature_factor
```

The normalized inputs are clamped to 0–1: humidity is humidity percent divided by 100, wind is speed divided by 70 km/h, and temperature is `(temperature_c - 15) / 30`. The surge and local stage are then calculated as:

```text
surge_height = (rain_fraction ** 1.35) * 3.8
               + atmospheric_intensity * 0.4

river_proximity = clamp(1 - river_distance_km / 22, 0, 1)
local_stage = surge_height * (0.35 + 0.65 * river_proximity)
runoff_depth = max(0, local_stage - relative_terrain_height)
```

After calculating runoff, the app sets cells more than 7 m above the reference to dry, lightly smooths the grid, clears invalid cells, and removes depths below 0.08 m.

Cells near a configured river line that are low enough receive a separate baseline depth of 1.8 m to represent a simplified permanent river channel. The channel-width rule is grid-dependent and is clamped between 1.5 km and 5.5 km.

The flood risk score is calculated from overland runoff depth and river proximity:

```text
risk = clamp((runoff_depth / 2) * 0.80
             + (atmospheric_intensity * river_proximity) * 0.20, 0, 1)
```

It is grouped using thresholds in the configuration: 0.20, 0.50, and 0.75. Flooded area counts cells with at least 0.08 m overland depth; high-risk area counts cells at or above 0.50 risk, and severe-risk area counts cells at or above 0.75 risk. Area is estimated from the statewide grid's approximate cell area.

### Why depth readings can differ

The app uses different depth arrays for different purposes:

- The map overlay, hover tooltip, and selected-location inspector use the **total-depth grid**, which is the greater of estimated overland depth and the 1.8 m baseline river-channel depth.
- The maximum-overland-depth and inundated-area metrics use **overland runoff only**. Therefore, a low-rain scenario can show no overland flooding in the summary while a point in a modeled river channel still reports baseline depth.
- Road and shelter exposure use **overland runoff only**. The permanent river-channel depth is not directly treated as road or shelter flooding by those checks.

The hover tooltip samples the nearest grid cell and displays depth rounded to centimeters and risk rounded to a whole percent. It does not trigger a server-side simulation for every mouse movement.

## Road safety, shelters, and routing

### Roads

The road data is derived from drivable OpenStreetMap ways. The asset builder filters out ways marked as private or inaccessible, ignores area features, and splits road geometry at mapped junctions to create graph segments. Runtime loading uses the processed binary segment cache when available, otherwise it reads and parses the compressed GeoJSON asset.

For each road segment, the safety analyzer samples the scenario's overland-depth and risk grids. Short segments use their geometry points; typical segments use the start, middle, and end; longer segments use several spaced points and include the endpoint. It uses the maximum sampled depth and subtracts an assumed embankment allowance. Bridges use a larger fixed allowance. Ferries are always classified as risky.

The thresholds in `config/simulation_config.yaml` are:

| Classification | Simulated depth |
| --- | ---: |
| Safe | Below 0.15 m |
| Risky | 0.15 m to less than 0.40 m |
| Blocked | 0.40 m or more |

All roads are considered for the road impact count and routing. For browser performance, the map displays at most 350 selected affected roads and longer bridges; this display limit does not limit the analysis network.

### Shelters

Shelters are loaded from `data/raw/shelters/assam_shelters.csv`. The records include coordinates and descriptive fields such as name, category, capacity, and contact number. If a shelter elevation is missing or non-positive, the app queries it from the DEM. Under a scenario, the shelter manager samples overland depth and risk at each shelter. A site with more than 0.40 m of estimated overland water is marked closed and its routes are treated as unreachable.

The app uses the shelter records provided with the project. It does not verify that a site is currently open, staffed, accessible, or has available capacity.

### Routes

The router creates a directed NetworkX road graph from the road segments. It respects mapped one-way direction and adds a reverse edge for two-way roads. The selected location and each shelter are snapped to nearby graph nodes. A Dijkstra search uses road distance as cost, multiplied by the configured safe-road or risky-road factor. Blocked roads are excluded from the usable path search; risky roads remain allowed by the app but carry a higher route cost.

Estimated travel time uses the configured average speed, currently 30 km/h. Routes containing risky segments receive an additional 30% time allowance and are labeled moderate risk; routes without risky segments are labeled low risk. Among reachable shelter routes, the app recommends the one with the shortest reported road distance.

These are modeled route estimates based on mapped connectivity. They are not turn-by-turn navigation and do not reflect live traffic, closures, vehicle type, actual ferry operation, or emergency responder instructions.

## Data and asset preparation

The normal dashboard run uses preprocessed files in `data/processed/`. The project includes the statewide DEM GeoTIFF and preprocessed road data. The builder can recreate the primary DEM and compressed road GeoJSON from its raw inputs:

```bash
python scripts/build_geospatial_assets.py
```

The build script expects:

- `data/raw/assam_boundary.geojson` — boundary features used to clip the DEM.
- `data/raw/assam_osm.pbf` — OSM extract used to create road geometry.
- `data/raw/terrain/copernicus_glo90/*.tif` — source Copernicus DEM tiles.

It writes:

- `data/processed/assam_statewide_dem.tif` — a merged, Assam-masked elevation raster.
- `data/processed/assam_osm_roads.geojson.gz` — compressed, filtered, junction-split road segments.

The asset builder requires `osmium`, Rasterio, and Shapely, which are listed in `requirements.txt`. Building assets can take substantially longer than launching the dashboard and is only necessary if the processed assets are absent or you intentionally want to rebuild them. Runtime may create `data/processed/assam_osm_segments.pkl` as a faster binary cache when it first parses the road GeoJSON.

## Configuration

Edit `config/simulation_config.yaml` to configure:

- Open-Meteo endpoint timeout and offline fallback weather values.
- Risk classification thresholds.
- Road safety cutoffs.
- Risky-road routing multiplier and assumed average travel speed.
- The configured DEM path and shelter CSV path.

Road files are currently loaded from the standard processed-data filenames in `data/processed/`. The `roads_cache` and `shelters_geojson` keys are present in the YAML file but are not used by the current managers.

**Implementation note:** the current flood engine contains its rainfall, humidity, wind, temperature, river-proximity, smoothing, and runoff formulas directly in `backend/simulation/engine.py`. The `simulation_coefficients` block in the YAML file—including its listed weights and maximum-depth value—is not read by that engine, so changing those entries alone will not alter the current flood calculations. Risk thresholds in `risk_thresholds` are read by the engine.

## Project structure

```text
app.py                                  Streamlit UI, scenario orchestration, and Folium map
main.py                                 Optional Streamlit launcher on port 8501
requirements.txt                        Python dependencies
config/simulation_config.yaml           Weather, risk, routing, and data-path settings
backend/config.py                       Configuration loading and project-relative paths
backend/terrain/dem_loader.py            DEM loading, resampling, masking, and point queries
backend/weather/open_meteo.py            Open-Meteo client and configured fallback
backend/simulation/engine.py              Rule-based flood-depth and risk calculations
backend/simulation/flood_visualizer.py    Flood overlay rendering and location inspection
backend/roads/road_network.py             Road asset loading and RoadSegment objects
backend/roads/road_safety.py              Road-depth sampling and classification
backend/shelters/shelter_manager.py       Shelter loading and scenario exposure checks
backend/routing/evacuation_router.py      Road graph, pathfinding, and route estimates
data/raw/                                 Boundary, OSM extract, shelter records, DEM tiles
data/processed/                           Statewide DEM and processed road assets/caches
scripts/build_geospatial_assets.py        Offline DEM and OSM road-asset builder
tests/                                    Unit and pipeline tests
```

## Tests

The repository contains tests for the terrain loader, weather client, simulation engine, and data pipeline. Run them from the project root with:

```bash
python -m pip install pytest
python -m pytest
```

The end-to-end pipeline test uses the processed local DEM and road assets and requests current weather. It may therefore use the weather fallback when offline, and it cannot run if its local data assets are missing.

## Troubleshooting

### The app reports that the DEM file is missing

Check that `data/processed/assam_statewide_dem.tif` exists and that `paths.dem_raster` in `config/simulation_config.yaml` points to it. If it is absent, restore the project's processed asset or run the asset builder after confirming that the boundary and Copernicus tiles are present.

### The app reports that road data is missing

Check for a processed road asset, normally `data/processed/assam_osm_segments.pkl` or `data/processed/assam_osm_roads.geojson.gz`. To rebuild from raw data, confirm `data/raw/assam_osm.pbf` exists and run `python scripts/build_geospatial_assets.py`. The builder also requires the Assam boundary and Copernicus tile files described above.

### Current weather shows a regional baseline

The Open-Meteo request may have timed out or returned an error. Check internet access and the API timeout in `config/simulation_config.yaml`. The app can still calculate a scenario with the configured fallback values. Use **Reset to current conditions** to make a fresh request.

### Map background tiles do not load

The app's vector and raster analyses use local files, but the displayed Esri basemap tiles are requested over the internet. Check connectivity and whether the network allows requests to the ArcGIS tile services.

### Streamlit cannot use port 8501

Another process may already be using it. Stop that process or start the app on a different port with `python -m streamlit run app.py --server.port 8502`.

### Initial startup is slower than later interactions

The first run loads a large road dataset and prepares shared backend services. If the road file is GeoJSON rather than the binary segment cache, the app may parse it and write `assam_osm_segments.pkl` for later starts. Rebuilding the geospatial assets is not part of normal dashboard startup.

## Limitations

- **No machine learning:** the model does not train on historical floods or make learned predictions.
- **No rainfall history:** the sliders provide one scenario amount. Previous hours or days of rainfall, soil saturation, infiltration, drainage, and retained surface water are not modeled.
- **No hydrodynamics:** the app does not solve a calibrated river-flow or floodplain model. It uses fixed reference river levels and configured river centerlines rather than measured river stages.
- **Uniform scenario inputs:** rainfall, temperature, humidity, and wind values are applied statewide, not varied using local gauges or gridded weather observations.
- **Approximate spatial resolution:** the 160 × 220 statewide grid is intended for broad scenario comparison, not parcel-level, street-level, or engineering depth assessment. Bilinear resampling smooths the source elevation data.
- **Simplified area estimates:** affected cell counts are converted using an approximate rectangular grid-cell area.
- **Road representation:** OSM completeness varies. Road depths are sampled at a small number of points per segment and adjusted using assumed embankment allowances.
- **Shelter status:** shelter locations and capacities are project data; operating status and capacity are not verified in real time.
- **Route assumptions:** no traffic, current closures, vehicle restrictions, or verified bridge/ferry operations are included. Estimated speed is configured, not observed.
- **External services:** Open-Meteo and Esri basemap tiles require network access. Weather has a fallback, but basemap tiles may not load offline.

## Data sources and attribution

- **Elevation:** Copernicus DEM GLO-90, accessed through the [AWS Registry of Open Data](https://registry.opendata.aws/copernicus-dem/). See the registry page for dataset documentation and terms.
- **Roads and boundary:** OpenStreetMap contributors. OSM data is licensed under the [Open Database License (ODbL)](https://www.openstreetmap.org/copyright). The included Assam extract is associated with [Geo2day's Assam data page](https://geo2day.com/asia/india/assam.html). OSM content changes over time; the included extract is a snapshot.
- **Weather:** [Open-Meteo API](https://open-meteo.com/), requested for current precipitation, temperature, humidity, wind speed, and wind direction.
- **Basemap tiles:** Esri ArcGIS World Street Map, World Topographic Map, National Geographic, and World Imagery services. Tile availability and service terms are subject to Esri's policies.
- **Shelters:** `data/raw/shelters/assam_shelters.csv` and the companion project GeoJSON are provided with this project. Check the source and currency of these records before reuse.
