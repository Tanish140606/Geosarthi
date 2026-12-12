"""
Interactive Flood Scenario Simulator & Safe Evacuation Route Planner (All Assam - State-Wide)
Disaster-Management Decision Support Dashboard.
Built with Streamlit, Folium, Apache ECharts, Rasterio, Shapely, and NetworkX.
"""
import base64
import sys
from pathlib import Path

import folium
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

# Ensure backend modules can be imported
sys.path.insert(0, str(Path(__file__).resolve().parent))

from backend.config import load_config
from backend.roads.road_network import RoadNetworkManager
from backend.roads.road_safety import RoadSafetyAnalyzer
from backend.routing.evacuation_router import EvacuationRouter
from backend.shelters.shelter_manager import ShelterManager
from backend.simulation.engine import FloodSimulationEngine, SimulationScenario
from backend.simulation.flood_visualizer import FloodVisualizer
from backend.terrain.dem_loader import DEMLoader
from backend.weather.open_meteo import WeatherService

ALL_ASSAM_BOUNDS = (90.16, 25.90, 95.71, 28.11)
ALL_ASSAM_CENTER = (26.25, 92.90)
MAX_MAP_ROADS = 350
CUSTOM_LOCATION_LABEL = "Custom location (map click or coordinates)"

DISTRICT_LOCATIONS = {
    CUSTOM_LOCATION_LABEL: None,
    "Guwahati (Kamrup Metro)": (26.1750, 91.7500),
    "Amingaon / Rangia (Kamrup Rural)": (26.1850, 91.6750),
    "Nalbari (Lower Assam)": (26.4450, 91.4420),
    "Barpeta Town (Lower Assam)": (26.3210, 91.0080),
    "Pathsala (Bajali)": (26.4950, 91.1780),
    "Bongaigaon (Lower Assam)": (26.4780, 90.5630),
    "Kokrajhar (Bodoland / BTAD)": (26.4020, 90.2720),
    "Goalpara (South Bank)": (26.1780, 90.6270),
    "Dhubri (West Assam Border)": (26.0220, 89.9820),
    "Mangaldai (Darrang)": (26.4380, 92.0320),
    "Udalguri (BTAD)": (26.7450, 92.0950),
    "Morigaon (Central Assam)": (26.2550, 92.3410),
    "Nagaon (Central Assam)": (26.3480, 92.6840),
    "Hojai / Lanka (Central Assam)": (26.0020, 92.8650),
    "Tezpur (Sonitpur / North Bank)": (26.6265, 92.8010),
    "Biswanath Chariali (North Bank)": (26.7320, 93.1550),
    "Golaghat Town (Upper Assam)": (26.5180, 93.9720),
    "Bokakhat / Kaziranga": (26.6350, 93.5920),
    "Jorhat (Upper Assam)": (26.7554, 94.2167),
    "Majuli (River Island)": (26.9620, 94.2250),
    "Sivasagar (Upper Assam)": (26.9850, 94.6320),
    "Sonari (Charaideo)": (27.0250, 94.9450),
    "North Lakhimpur (North Bank)": (27.2350, 94.1050),
    "Dhemaji (Upper North Bank)": (27.4820, 94.5820),
    "Dibrugarh (Upper Assam)": (27.4812, 94.9125),
    "Tinsukia (Upper East Assam)": (27.5020, 95.3620),
    "Digboi / Margherita": (27.3850, 95.6250),
    "Diphu (Karbi Anglong)": (25.8450, 93.4320),
    "Haflong (Dima Hasao Hills)": (25.1720, 93.0250),
    "Silchar (Cachar / Barak Valley)": (24.8260, 92.7975),
    "Karimganj (Barak Valley)": (24.8650, 92.3550),
    "Hailakandi (Barak Valley)": (24.6850, 92.5650),
}

SCENARIO_PRESETS = {
    "Moderate (85 mm)": (85.0, 29.0, 82.0, 18.0),
    "Heavy (180 mm)": (180.0, 30.0, 90.0, 32.0),
    "Extreme (300 mm)": (300.0, 32.0, 96.0, 48.0),
}


st.set_page_config(
    page_title="Assam Flood Scenario Simulator",
    page_icon=":material/flood:",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_backend_services():
    """Initialize and share heavy geospatial services across sessions."""
    config = load_config()
    dem_loader = DEMLoader()
    weather_svc = WeatherService()
    sim_engine = FloodSimulationEngine()
    road_mgr = RoadNetworkManager(dem_loader=dem_loader)
    road_safety = RoadSafetyAnalyzer()
    shelter_mgr = ShelterManager(dem_loader=dem_loader)
    router = EvacuationRouter()

    roads = road_mgr.load_or_fetch_roads()
    shelters = shelter_mgr.get_all_shelters()

    return {
        "config": config,
        "dem_loader": dem_loader,
        "weather_svc": weather_svc,
        "sim_engine": sim_engine,
        "road_mgr": road_mgr,
        "road_safety": road_safety,
        "shelter_mgr": shelter_mgr,
        "router": router,
        "roads": roads,
        "shelters": shelters,
    }


@st.cache_data(show_spinner=False, max_entries=16)
def _cached_terrain_grid(_dem_loader):
    return _dem_loader.load_grid_by_bounds(
        ALL_ASSAM_BOUNDS[0],
        ALL_ASSAM_BOUNDS[1],
        ALL_ASSAM_BOUNDS[2],
        ALL_ASSAM_BOUNDS[3],
        target_size=(160, 220),
    )


@st.cache_data(show_spinner=False, max_entries=16)
def _cached_simulation(
    _engine,
    _terrain_grid,
    rainfall_mm,
    temperature_c,
    relative_humidity_pct,
    wind_speed_kmh,
):
    """Reuse a scenario result across Streamlit reruns; terrain is cached statewide."""
    scenario = SimulationScenario(
        rainfall_mm=rainfall_mm,
        temperature_c=temperature_c,
        relative_humidity_pct=relative_humidity_pct,
        wind_speed_kmh=wind_speed_kmh,
    )
    return _engine.run_simulation(scenario, _terrain_grid)


@st.cache_data(show_spinner=False, max_entries=12)
def _cached_road_impact(
    _analyzer,
    _roads,
    _result,
    rainfall_mm,
    temperature_c,
    relative_humidity_pct,
    wind_speed_kmh,
):
    """Cache coordinate sampling and keep a compact status snapshot per scenario."""
    summary = _analyzer.evaluate_roads(_roads, _result)
    statuses = [(road.simulated_water_depth_m, road.risk_score, road.status) for road in _roads]
    return summary, statuses


def _restore_road_statuses(roads, statuses):
    for road, (depth, risk, status) in zip(roads, statuses):
        road.simulated_water_depth_m = depth
        road.risk_score = risk
        road.status = status


@st.cache_data(show_spinner=False, max_entries=24)
def _cached_routes(
    _router,
    user_lat,
    user_lon,
    _shelters,
    _roads,
    rainfall_mm,
    temperature_c,
    relative_humidity_pct,
    wind_speed_kmh,
):
    return _router.evaluate_evacuation_routes(
        user_lat=user_lat,
        user_lon=user_lon,
        shelters=_shelters,
        roads=_roads,
        allow_risky_roads=True,
    )


@st.cache_data(show_spinner=False, ttl=900, max_entries=64)
def _cached_weather(_weather_service, lat, lon):
    return _weather_service.get_current_weather(lat, lon)


@st.cache_data(show_spinner=False, max_entries=12)
def _cached_sensitivity_curve(
    _engine,
    _terrain_grid,
    temperature_c,
    relative_humidity_pct,
    wind_speed_kmh,
):
    """Compute statewide exposure across standard rainfall milestones."""
    rainfall_steps = [0, 40, 80, 120, 160, 200, 250, 300, 350]
    rows = []
    for rain in rainfall_steps:
        res = _engine.run_simulation(
            SimulationScenario(
                rainfall_mm=float(rain),
                temperature_c=temperature_c,
                relative_humidity_pct=relative_humidity_pct,
                wind_speed_kmh=wind_speed_kmh,
            ),
            _terrain_grid,
        )
        rows.append(
            {
                "Rainfall (mm)": f"{rain}",
                "Inundated area (km²)": round(float(res.flooded_area_sq_km), 1),
                "Severe risk area (km²)": round(float(res.severe_risk_area_sq_km), 1),
                "Max depth (m)": round(float(res.max_water_depth_m), 2),
            }
        )
    return pd.DataFrame(rows)


def _map_road_sample(roads, limit=MAX_MAP_ROADS):
    """Keep map payload compact while retaining major bridges and affected roads."""
    candidates = [
        r
        for r in roads
        if r.status in ("RISKY", "BLOCKED") or (r.is_bridge and r.length_km >= 0.5)
    ]
    candidates.sort(
        key=lambda r: (
            r.status == "BLOCKED",
            r.is_bridge,
            r.simulated_water_depth_m,
            r.length_km,
        ),
        reverse=True,
    )
    return candidates[:limit]


def _simplify_coordinates(coords, max_points=40):
    if len(coords) <= max_points:
        return coords
    indices = np.linspace(0, len(coords) - 1, max_points, dtype=int)
    return [coords[i] for i in indices]


def _add_depth_hover(map_object, sim_result):
    """Add a browser-only tooltip sampling the active simulation grid under the cursor."""
    min_lon, min_lat, max_lon, max_lat = sim_result.bounds
    rows, cols = sim_result.water_depth_m.shape
    depth_cm = np.clip(np.rint(sim_result.water_depth_m * 100), 0, 65535).astype("<u2")
    risk_pct = np.clip(np.rint(sim_result.risk_score_matrix * 100), 0, 100).astype(np.uint8)
    depth_data = base64.b64encode(depth_cm.tobytes()).decode("ascii")
    risk_data = base64.b64encode(risk_pct.tobytes()).decode("ascii")

    hover_script = f"""
    <script>
    window.addEventListener("load", function () {{
      const map = window["{map_object.get_name()}"];
      if (!map) return;
      const decode = (encoded) => {{
        const binary = atob(encoded);
        const values = new Uint8Array(binary.length);
        for (let i = 0; i < binary.length; i++) values[i] = binary.charCodeAt(i);
        return values;
      }};
      const depthBytes = decode("{depth_data}");
      const riskValues = decode("{risk_data}");
      const tooltip = L.tooltip({{direction: "top", offset: [0, -10], opacity: 0.96}});
      map.on("mousemove", function (event) {{
        const lat = event.latlng.lat, lon = event.latlng.lng;
        if (lat < {min_lat} || lat > {max_lat} || lon < {min_lon} || lon > {max_lon}) {{
          map.closeTooltip(tooltip);
          return;
        }}
        const row = Math.min({rows - 1}, Math.max(0, Math.floor(({max_lat} - lat) / ({max_lat} - {min_lat}) * ({rows - 1}))));
        const col = Math.min({cols - 1}, Math.max(0, Math.floor((lon - {min_lon}) / ({max_lon} - {min_lon}) * ({cols - 1}))));
        const index = row * {cols} + col;
        const byteIndex = index * 2;
        const depth = (depthBytes[byteIndex] | (depthBytes[byteIndex + 1] << 8)) / 100;
        const risk = riskValues[index];
        tooltip.setLatLng(event.latlng).setContent(
          "<b>Estimated depth:</b> " + depth.toFixed(2) + " m<br><b>Risk:</b> " + risk + "%"
        ).addTo(map);
      }});
      map.on("mouseout", function () {{ map.closeTooltip(tooltip); }});
    }});
    </script>
    """
    map_object.get_root().html.add_child(folium.Element(hover_script))


def _on_district_change():
    choice = st.session_state.district_selector
    coords = DISTRICT_LOCATIONS.get(choice)
    if coords is not None:
        st.session_state.user_lat = float(coords[0])
        st.session_state.user_lon = float(coords[1])
        st.session_state.lat_input = float(coords[0])
        st.session_state.lon_input = float(coords[1])
        st.session_state.last_processed_click = (round(coords[0], 4), round(coords[1], 4))


def _on_coord_change():
    st.session_state.user_lat = float(st.session_state.lat_input)
    st.session_state.user_lon = float(st.session_state.lon_input)
    st.session_state.district_selector = CUSTOM_LOCATION_LABEL


def _on_preset_change():
    preset = st.session_state.scenario_preset
    if preset in SCENARIO_PRESETS:
        rain, temp, hum, wind = SCENARIO_PRESETS[preset]
        st.session_state.sim_rainfall = rain
        st.session_state.sim_temp = temp
        st.session_state.sim_humidity = hum
        st.session_state.sim_wind = wind


def _on_slider_change():
    st.session_state.scenario_preset = None


def _reset_live_scenario(weather_service, lat, lon):
    """Fetch fresh conditions and reset slider state."""
    weather = weather_service.get_current_weather(lat, lon)
    st.session_state["live_weather_override"] = (round(lat, 2), round(lon, 2), weather)
    st.session_state.sim_rainfall = float(weather.precipitation_mm)
    st.session_state.sim_temp = float(weather.temperature_c)
    st.session_state.sim_humidity = float(weather.relative_humidity_pct)
    st.session_state.sim_wind = float(weather.wind_speed_kmh)
    st.session_state.scenario_preset = None


@st.dialog("Methodology & emergency disclaimer", width="large")
def show_model_guide():
    st.warning(
        "This is an educational decision-support prototype. Flood depths and evacuation routes are generated from simplified rules and mapped data—they are not official forecasts, observed water levels, or emergency-service instructions.",
        title="Do not use for real emergencies",
        icon=":material/warning:",
    )
    st.markdown(
        """
        #### How the rule-based scenario model works
        1. **Terrain & river reference:** Copernicus GLO-90 elevation data is resampled to a 160 × 220 statewide grid. Each cell is compared against east-to-west reference river elevations along the Brahmaputra and Barak valleys.
        2. **Rainfall runoff threshold:** Rainfall up to `40 mm` produces no overland runoff; above `40 mm`, surge height scales progressively up to `300 mm` and attenuates with distance from mapped river centerlines (`22 km` reach).
        3. **Road & bridge embankments:** Road segments sample overland depth along their geometry and subtract an embankment allowance (`3.5 m` for bridges). Segments are classified as **Safe** (`< 0.15 m`), **Risky** (`0.15–0.40 m`), or **Blocked** (`≥ 0.40 m`).
        4. **Dijkstra evacuation routing:** Routes follow drivable OpenStreetMap ways on a directed NetworkX graph, penalizing risky segments (`3.5×` cost) and excluding blocked segments.
        """
    )


def _location_status_badge(status_label: str):
    if status_label == "DRY / SAFE":
        st.badge("Dry / safe", icon=":material/check_circle:", color="green")
    elif status_label == "MODERATE WATER":
        st.badge("Moderate water", icon=":material/water:", color="orange")
    else:
        st.badge(status_label.title(), icon=":material/flood:", color="red")


def _route_risk_badge(risk_level: str):
    if risk_level == "LOW":
        st.badge("Low risk", icon=":material/verified_user:", color="green")
    elif risk_level == "MODERATE":
        st.badge("Moderate risk", icon=":material/warning:", color="orange")
    else:
        st.badge(f"{risk_level.title()} risk", icon=":material/dangerous:", color="red")


def _build_folium_map(
    *,
    is_dark_theme: bool,
    user_lat: float,
    user_lon: float,
    loc_metrics: dict,
    res_simulated,
    sim_rain: float,
    roads: list,
    shelters: list,
    all_routes: list,
    recommended_route,
    show_flood_layer: bool,
    show_roads: bool,
    show_shelters: bool,
    show_route: bool,
):
    m = folium.Map(
        location=[ALL_ASSAM_CENTER[0], ALL_ASSAM_CENTER[1]],
        zoom_start=7,
        tiles=None,
        control_scale=True,
    )

    if is_dark_theme:
        popup_bg, popup_fg, popup_heading, popup_muted, border_col, link_col = (
            "#132232",
            "#e6eff5",
            "#7dd3fc",
            "#9fb3c4",
            "#243b4d",
            "#2dd4bf",
        )
    else:
        popup_bg, popup_fg, popup_heading, popup_muted, border_col, link_col = (
            "#ffffff",
            "#0f172a",
            "#0f766e",
            "#475569",
            "#cbd5e1",
            "#0f766e",
        )

    m.get_root().header.add_child(
        folium.Element(
            f"""
            <style>
              .leaflet-control-layers, .leaflet-bar a {{
                background: {popup_bg} !important;
                color: {popup_fg} !important;
                border-color: {border_col} !important;
              }}
              .leaflet-control-layers-separator {{ border-top-color: {border_col} !important; }}
              .leaflet-control-attribution {{
                background: {popup_bg}cc !important;
                color: {popup_muted} !important;
              }}
              .leaflet-control-attribution a {{ color: {link_col} !important; }}
              .leaflet-popup-content-wrapper, .leaflet-popup-tip {{
                background: {popup_bg} !important;
                color: {popup_fg} !important;
                border: 1px solid {border_col};
              }}
              .leaflet-popup-content {{ color: {popup_fg} !important; font-family: Inter, system-ui, sans-serif; font-size: 13px; line-height: 1.45; }}
              .leaflet-tooltip {{
                background: {popup_bg} !important;
                color: {popup_fg} !important;
                border: 1px solid {border_col} !important;
                box-shadow: 0 5px 16px rgba(0, 0, 0, .25);
              }}
            </style>
            """
        )
    )

    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Street Map",
        name="Esri World Street Map",
        overlay=False,
        control=True,
    ).add_to(m)

    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Topo Map",
        name="Esri Topographic & Terrain",
        overlay=False,
        control=True,
    ).add_to(m)

    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/NatGeo_World_Map/MapServer/tile/{z}/{y}/{x}",
        attr="National Geographic",
        name="National Geographic Physical",
        overlay=False,
        control=True,
    ).add_to(m)

    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery",
        name="Esri Satellite Imagery",
        overlay=False,
        control=True,
    ).add_to(m)

    if show_flood_layer and sim_rain >= 40.0 and res_simulated.max_water_depth_m >= 0.10:
        flood_uri, flood_bounds = FloodVisualizer.create_flood_overlay_image(
            res_simulated, mode="depth", alpha=0.72
        )
        if flood_uri is not None:
            folium.raster_layers.ImageOverlay(
                image=flood_uri,
                bounds=flood_bounds,
                opacity=0.75,
                name="Simulated inundation depth",
            ).add_to(m)

    if show_roads:
        display_roads = _map_road_sample(roads)
        for r in display_roads:
            if r.status == "SAFE":
                color = "#10b981"
                weight = 5 if r.is_bridge else 3
                dash_array = None
            elif r.status == "RISKY":
                color = "#f59e0b"
                weight = 6 if r.is_bridge else 4
                dash_array = "5, 5"
            else:
                color = "#ef4444"
                weight = 6 if r.is_bridge else 4
                dash_array = "2, 6"

            bridge_badge = " · <b>River bridge</b>" if r.is_bridge else ""
            popup_html = f"""
            <div style="min-width: 180px;">
                <div style="font-weight:700; color:{popup_heading}; margin-bottom:4px;">{r.name}{bridge_badge}</div>
                <b>Type:</b> {r.highway_type}<br>
                <b>Status:</b> <span style="color:{color}; font-weight:700;">{r.status}</span><br>
                <b>Road water depth:</b> {r.simulated_water_depth_m:.2f} m<br>
                <b>Base elevation:</b> {r.base_elevation_m:.1f} m<br>
                <b>Length:</b> {r.length_km:.2f} km
            </div>
            """
            folium.PolyLine(
                locations=_simplify_coordinates(r.coordinates),
                color=color,
                weight=weight,
                opacity=0.9,
                dash_array=dash_array,
                popup=folium.Popup(popup_html, max_width=270),
                tooltip=f"{r.name} — {r.status} ({r.simulated_water_depth_m:.2f} m, {r.base_elevation_m:.0f} m MSL)",
            ).add_to(m)

    if show_shelters:
        route_dict = {r.shelter_id: r for r in all_routes}
        for s in shelters:
            r_info = route_dict.get(s.id)
            is_reach = r_info.is_reachable if r_info else s.is_open

            if is_reach:
                icon_color = "green"
                status_color = "#10b981" if is_dark_theme else "#059669"
                status_text = f"<span style='color:{status_color}; font-weight:700;'>REACHABLE</span>"
            else:
                icon_color = "red"
                status_color = "#f87171" if is_dark_theme else "#dc2626"
                reason = r_info.unreachable_reason if r_info else s.unreachable_reason
                status_text = f"<span style='color:{status_color}; font-weight:700;'>UNREACHABLE</span><br><small style='color:{popup_muted};'>{reason or 'Roads flooded'}</small>"

            shelter_popup = f"""
            <div style="min-width: 195px;">
                <div style="font-weight:700; font-size:14px; margin-bottom:4px; color:{popup_heading};">{s.name}</div>
                <b>Category:</b> {s.category}<br>
                <b>Status:</b> {status_text}<br>
                <b>Ground elevation:</b> {s.elevation_m:.1f} m MSL<br>
                <b>Site water depth:</b> {s.ground_water_depth_m:.2f} m<br>
                <b>Capacity:</b> {s.capacity:,} persons<br>
                <b>Contact:</b> {s.contact_number}<br>
                <b>Route distance:</b> {f"{r_info.total_distance_km:.2f} km" if (r_info and r_info.is_reachable) else "N/A"}<br>
                <b>Est. travel time:</b> {f"{r_info.estimated_time_mins:.0f} mins" if (r_info and r_info.is_reachable) else "N/A"}
            </div>
            """
            folium.Marker(
                location=[s.latitude, s.longitude],
                icon=folium.Icon(color=icon_color, icon="home", prefix="fa"),
                popup=folium.Popup(shelter_popup, max_width=290),
                tooltip=f"Shelter: {s.name} ({s.elevation_m:.0f} m MSL · {'Reachable' if is_reach else 'Unreachable'})",
            ).add_to(m)

    folium.Marker(
        location=[user_lat, user_lon],
        icon=folium.Icon(color="blue", icon="user", prefix="fa"),
        popup=(
            f"<div style='min-width:165px;'>"
            f"<div style='font-weight:700; color:{popup_heading}; margin-bottom:4px;'>Selected location</div>"
            f"<b>Lat / Lon:</b> {user_lat:.4f}° N, {user_lon:.4f}° E<br>"
            f"<b>Ground elev:</b> {loc_metrics['ground_elevation_m']} m<br>"
            f"<b>Water depth:</b> {loc_metrics['water_depth_m']} m<br>"
            f"<b>Risk:</b> {loc_metrics['risk_score_pct']}%</div>"
        ),
        tooltip="Selected location",
    ).add_to(m)

    if show_route and recommended_route and len(recommended_route.path_coordinates) >= 2:
        folium.PolyLine(
            locations=recommended_route.path_coordinates,
            color="#0284c7",
            weight=8,
            opacity=0.95,
            tooltip=f"Evacuation route to {recommended_route.shelter_name} ({recommended_route.total_distance_km:.2f} km)",
        ).add_to(m)

        folium.Marker(
            location=recommended_route.shelter_coords,
            icon=folium.Icon(color="darkgreen", icon="flag-checkered", prefix="fa"),
            popup=(
                f"<div style='min-width:180px;'>"
                f"<div style='font-weight:700; color:{popup_heading}; margin-bottom:4px;'>Recommended shelter</div>"
                f"<b>{recommended_route.shelter_name}</b><br>"
                f"<b>Distance:</b> {recommended_route.total_distance_km:.2f} km<br>"
                f"<b>Estimated time:</b> {recommended_route.estimated_time_mins:.0f} mins</div>"
            ),
            tooltip=f"Recommended shelter: {recommended_route.shelter_name}",
        ).add_to(m)

    folium.LayerControl(position="topright").add_to(m)
    _add_depth_hover(m, res_simulated)
    return m


# --- INITIALIZE SERVICES & SESSION STATE ---
services = get_backend_services()
dem_loader = services["dem_loader"]
weather_svc = services["weather_svc"]
sim_engine = services["sim_engine"]
road_safety = services["road_safety"]
shelter_mgr = services["shelter_mgr"]
router = services["router"]
roads = services["roads"]
shelters = services["shelters"]

if "user_lat" not in st.session_state:
    st.session_state.user_lat = 26.1750
if "user_lon" not in st.session_state:
    st.session_state.user_lon = 91.7500
if "lat_input" not in st.session_state:
    st.session_state.lat_input = float(st.session_state.user_lat)
if "lon_input" not in st.session_state:
    st.session_state.lon_input = float(st.session_state.user_lon)
if "district_selector" not in st.session_state:
    st.session_state.district_selector = "Guwahati (Kamrup Metro)"
if "last_processed_click" not in st.session_state:
    st.session_state.last_processed_click = (
        round(st.session_state.user_lat, 4),
        round(st.session_state.user_lon, 4),
    )
if "scenario_preset" not in st.session_state:
    st.session_state.scenario_preset = None


# --- SIDEBAR: LOCATION & SCENARIO CONTROLS ---
with st.sidebar:
    st.subheader("Location", icon=":material/location_on:")
    st.selectbox(
        "District or town",
        options=list(DISTRICT_LOCATIONS.keys()),
        key="district_selector",
        on_change=_on_district_change,
        help="Jump to a district center or click directly on the map.",
    )

    col_c1, col_c2 = st.columns(2)
    with col_c1:
        st.number_input(
            "Latitude (°N)",
            key="lat_input",
            format="%.4f",
            step=0.01,
            on_change=_on_coord_change,
        )
    with col_c2:
        st.number_input(
            "Longitude (°E)",
            key="lon_input",
            format="%.4f",
            step=0.01,
            on_change=_on_coord_change,
        )

    user_lat = float(st.session_state.user_lat)
    user_lon = float(st.session_state.user_lon)

    weather_lat, weather_lon = round(user_lat, 2), round(user_lon, 2)
    weather_override = st.session_state.get("live_weather_override")
    if weather_override and weather_override[:2] == (weather_lat, weather_lon):
        live_weather = weather_override[2]
    else:
        live_weather = _cached_weather(weather_svc, weather_lat, weather_lon)

    if "sim_rainfall" not in st.session_state:
        st.session_state.sim_rainfall = float(live_weather.precipitation_mm)
        st.session_state.sim_temp = float(live_weather.temperature_c)
        st.session_state.sim_humidity = float(live_weather.relative_humidity_pct)
        st.session_state.sim_wind = float(live_weather.wind_speed_kmh)

    st.space("small")
    with st.container(horizontal=True, vertical_alignment="center"):
        st.markdown("**Observed weather**")
        if live_weather.is_live:
            st.badge("Live", icon=":material/sensors:", color="green")
        else:
            st.badge("Baseline", icon=":material/cloud_off:", color="orange")

    st.table(
        {
            ":material/rainy: Rainfall": f"{live_weather.precipitation_mm:.1f} mm",
            ":material/thermostat: Temperature": f"{live_weather.temperature_c:.1f} °C",
            ":material/humidity_percentage: Humidity": f"{live_weather.relative_humidity_pct:.0f}%",
            ":material/air: Wind speed": f"{live_weather.wind_speed_kmh:.1f} km/h",
        },
        border="horizontal",
        alt="Observed or baseline weather conditions for the selected coordinates",
    )

    st.space("small")
    st.subheader("Scenario controls", icon=":material/tune:")
    st.pills(
        "Scenario preset",
        options=list(SCENARIO_PRESETS.keys()),
        selection_mode="single",
        key="scenario_preset",
        on_change=_on_preset_change,
        help="Load a monsoon intensity preset or adjust sliders manually below.",
    )

    sim_rain = st.slider(
        "Rainfall (mm)",
        min_value=0.0,
        max_value=350.0,
        step=5.0,
        key="sim_rainfall",
        on_change=_on_slider_change,
        help="Scenario rainfall depth. Overland runoff begins above 40 mm.",
    )
    sim_temp = st.slider(
        "Temperature (°C)",
        min_value=15.0,
        max_value=45.0,
        step=1.0,
        key="sim_temp",
        on_change=_on_slider_change,
    )
    sim_hum = st.slider(
        "Relative humidity (%)",
        min_value=20.0,
        max_value=100.0,
        step=5.0,
        key="sim_humidity",
        on_change=_on_slider_change,
    )
    sim_wind = st.slider(
        "Wind speed (km/h)",
        min_value=0.0,
        max_value=80.0,
        step=2.0,
        key="sim_wind",
        on_change=_on_slider_change,
    )

    st.button(
        "Reset to current weather",
        icon=":material/restart_alt:",
        type="primary",
        width="stretch",
        on_click=_reset_live_scenario,
        args=(weather_svc, weather_lat, weather_lon),
    )


# --- RUN STATE-WIDE SIMULATION ---
current_scenario = SimulationScenario(
    rainfall_mm=float(live_weather.precipitation_mm),
    temperature_c=float(live_weather.temperature_c),
    relative_humidity_pct=float(live_weather.relative_humidity_pct),
    wind_speed_kmh=float(live_weather.wind_speed_kmh),
)
simulated_scenario = SimulationScenario(
    rainfall_mm=sim_rain,
    temperature_c=sim_temp,
    relative_humidity_pct=sim_hum,
    wind_speed_kmh=sim_wind,
)

terrain_grid = _cached_terrain_grid(dem_loader)

res_current = _cached_simulation(
    sim_engine,
    terrain_grid,
    current_scenario.rainfall_mm,
    current_scenario.temperature_c,
    current_scenario.relative_humidity_pct,
    current_scenario.wind_speed_kmh,
)
res_simulated = _cached_simulation(
    sim_engine,
    terrain_grid,
    simulated_scenario.rainfall_mm,
    simulated_scenario.temperature_c,
    simulated_scenario.relative_humidity_pct,
    simulated_scenario.wind_speed_kmh,
)

road_impact, road_statuses = _cached_road_impact(
    road_safety, roads, res_simulated, sim_rain, sim_temp, sim_hum, sim_wind
)
_restore_road_statuses(roads, road_statuses)
shelter_mgr.evaluate_shelters_under_simulation(res_simulated)
all_routes, recommended_route = _cached_routes(
    router,
    user_lat,
    user_lon,
    shelters,
    roads,
    sim_rain,
    sim_temp,
    sim_hum,
    sim_wind,
)
reachable_routes = [r for r in all_routes if r.is_reachable]
loc_metrics = FloodVisualizer.get_location_flood_metrics(
    user_lat, user_lon, terrain_grid, res_simulated
)


# --- HEADER BAR ---
with st.container(horizontal=True, vertical_alignment="center"):
    with st.container(gap=None):
        st.title("Assam flood scenario simulator", anchor=False)
        st.caption(
            "Statewide flood exposure, terrain inspection, and road-network evacuation routing across 35 districts."
        )
    with st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center", width="content"):
        if res_simulated.severe_risk_area_sq_km >= 500 or road_impact["blocked_percentage"] >= 10.0:
            st.badge("High severity scenario", icon=":material/flood:", color="red")
        elif res_simulated.flooded_area_sq_km >= 100 or road_impact["blocked_roads"] > 0:
            st.badge("Elevated scenario", icon=":material/warning:", color="orange")
        else:
            st.badge("Low overland exposure", icon=":material/check_circle:", color="green")

        if st.button("Model guide", icon=":material/menu_book:", type="secondary", key="model_guide_btn"):
            show_model_guide()


# --- STATEWIDE KPI STRIP ---
delta_depth = res_simulated.max_water_depth_m - res_current.max_water_depth_m
delta_flooded = res_simulated.flooded_area_sq_km - res_current.flooded_area_sq_km
cutoff_count = len(shelters) - len(reachable_routes)

with st.grid(4, gap="medium"):
    st.metric(
        "Max estimated depth",
        f"{res_simulated.max_water_depth_m:.2f} m",
        delta=0 if abs(delta_depth) <= 0.01 else f"{delta_depth:+.2f} m",
        delta_description="same as current" if abs(delta_depth) <= 0.01 else "vs. current",
        delta_color="inverse",
        icon=":material/water:",
        border=True,
        height="stretch",
        help="Peak simulated water depth across the 160×220 Assam grid.",
    )
    st.metric(
        "Inundated area",
        f"{res_simulated.flooded_area_sq_km:,.0f} km²",
        delta=0 if abs(delta_flooded) <= 1.0 else f"{delta_flooded:+.0f} km²",
        delta_description=f"{res_simulated.severe_risk_area_sq_km:,.0f} km² severe risk",
        delta_color="inverse",
        icon=":material/flood:",
        border=True,
        height="stretch",
        help="Overland cells with ≥ 0.08 m estimated runoff depth.",
    )
    st.metric(
        "Impassable roads",
        f"{road_impact['blocked_roads']:,} / {road_impact['total_roads']:,}",
        delta=0 if road_impact["blocked_roads"] == 0 else f"{road_impact['blocked_percentage']:.1f}%",
        delta_description=f"{road_impact['risky_roads']:,} risky segments",
        delta_color="inverse",
        icon=":material/add_road:",
        border=True,
        height="stretch",
        help="Segments with simulated depth ≥ 0.40 m above embankment allowance.",
    )
    st.metric(
        "Reachable shelters",
        f"{len(reachable_routes)} / {len(shelters)}",
        delta=0 if cutoff_count == 0 else f"-{cutoff_count}",
        delta_description="all reachable" if cutoff_count == 0 else f"{cutoff_count} cut off",
        delta_color="normal",
        icon=":material/night_shelter:",
        border=True,
        height="stretch",
        help="Designated shelters with an unblocked road path from your selected point.",
    )


# --- SELECTED LOCATION & RECOMMENDED EVACUATION ROUTE CARDS ---
loc_col, route_col = st.columns([1, 1.2], gap="medium")

with loc_col:
    with st.container(border=True, height="stretch"):
        with st.container(horizontal=True, vertical_alignment="center"):
            with st.container(gap=None):
                st.markdown("**Selected location**")
                st.caption(f"{user_lat:.4f}° N, {user_lon:.4f}° E · {st.session_state.district_selector}")
            with st.container(horizontal=True, horizontal_alignment="right", width="content"):
                _location_status_badge(loc_metrics["status"])

        with st.grid(2, gap="small"):
            st.metric(
                "Ground elevation",
                f"{loc_metrics['ground_elevation_m']} m",
                help="Terrain height above mean sea level (MSL).",
            )
            st.metric(
                "Estimated water depth",
                f"{loc_metrics['water_depth_m']} m",
                help="Includes 1.8 m baseline river channel depth near modeled river lines.",
            )
            st.metric(
                "Water surface level",
                f"{loc_metrics['water_surface_level_m']} m MSL",
            )
            st.metric(
                "Local risk score",
                f"{loc_metrics['risk_score_pct']}%",
            )

with route_col:
    with st.container(border=True, height="stretch"):
        with st.container(horizontal=True, vertical_alignment="center"):
            with st.container(gap=None):
                st.markdown("**Evacuation recommendation**")
                if recommended_route:
                    st.caption(f"Shelter ID: {recommended_route.shelter_id}")
                else:
                    st.caption("No reachable shelter under active scenario")
            with st.container(horizontal=True, horizontal_alignment="right", width="content"):
                if recommended_route:
                    _route_risk_badge(recommended_route.route_risk_level)
                else:
                    st.badge("Route blocked", icon=":material/block:", color="red")

        if recommended_route:
            st.subheader(recommended_route.shelter_name, anchor=False)
            has_bridge = any(
                "Bridge" in seg or "Setu" in seg
                for seg in recommended_route.road_segments_used
            )
            with st.grid(3, gap="small"):
                st.metric("Route distance", f"{recommended_route.total_distance_km:.2f} km")
                st.metric("Est. travel time", f"{recommended_route.estimated_time_mins:.0f} min")
                st.metric("River crossing", "Open bridge" if has_bridge else "No crossing")

            corridors = (
                list(dict.fromkeys(recommended_route.road_segments_used))
                if recommended_route.road_segments_used
                else ["Direct local arterial connector"]
            )
            st.caption(f"**Route corridors:** {' → '.join(corridors[:8])}" + (" …" if len(corridors) > 8 else ""))
        else:
            st.error(
                "No safe road connection to a designated shelter was found from this location under the current scenario.",
                title="No passable route",
                icon=":material/route:",
            )


# --- MAIN ANALYTICAL TABS ---
tab_map, tab_analytics, tab_shelters, tab_notes = st.tabs(
    [
        ":material/map: Flood & evacuation map",
        ":material/analytics: Impact analytics",
        ":material/night_shelter: Shelter directory",
        ":material/info: Model notes",
    ]
)

with tab_map:
    shelter_layer_label = f"Shelters ({len(shelters)})"
    layer_options = ["Flood depth", "Roads & bridges", shelter_layer_label, "Recommended route"]

    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            selected_layers = st.pills(
                "Map layers",
                options=layer_options,
                default=layer_options,
                selection_mode="multi",
                label_visibility="collapsed",
                key="map_layer_pills",
            )
            with st.container(horizontal=True, horizontal_alignment="right", width="content"):
                with st.popover("Legend", icon=":material/legend_toggle:"):
                    st.markdown(
                        """
                        **Flood depth overlay**
                        - Light blue (`0.1 m`): Shallow standing water
                        - Medium blue (`0.6 m`): Moderate inundation
                        - Deep blue (`1.8 m+`): River channel / deep deluge

                        **Roads & bridges**
                        - :green[**Solid green**]: Safe (`< 0.15 m`)
                        - :orange[**Dashed orange**]: Risky (`0.15–0.40 m`) or ferry
                        - :red[**Dotted red**]: Blocked (`≥ 0.40 m`)
                        - :blue[**Bold blue line**]: Recommended evacuation route

                        **Markers**
                        - Blue pin: Your selected inspection point
                        - Green / red pins: Reachable / unreachable shelters
                        """
                    )

        active_layers = set(selected_layers or [])
        is_dark = st.context.theme.type == "dark"

        folium_map = _build_folium_map(
            is_dark_theme=is_dark,
            user_lat=user_lat,
            user_lon=user_lon,
            loc_metrics=loc_metrics,
            res_simulated=res_simulated,
            sim_rain=sim_rain,
            roads=roads,
            shelters=shelters,
            all_routes=all_routes,
            recommended_route=recommended_route,
            show_flood_layer="Flood depth" in active_layers,
            show_roads="Roads & bridges" in active_layers,
            show_shelters=shelter_layer_label in active_layers,
            show_route="Recommended route" in active_layers,
        )

        map_output = st_folium(
            folium_map,
            use_container_width=True,
            height=580,
            returned_objects=["last_clicked"],
            key="assam_disaster_map",
        )
        st.caption(
            "Click anywhere inside Assam bounds to move the inspection pin. Hover over the map to read estimated depth and risk."
        )

    if map_output and map_output.get("last_clicked"):
        click_lat = round(float(map_output["last_clicked"]["lat"]), 4)
        click_lon = round(float(map_output["last_clicked"]["lng"]), 4)
        click_pair = (click_lat, click_lon)
        if click_pair != st.session_state.last_processed_click:
            if (ALL_ASSAM_BOUNDS[1] <= click_lat <= ALL_ASSAM_BOUNDS[3]) and (
                ALL_ASSAM_BOUNDS[0] <= click_lon <= ALL_ASSAM_BOUNDS[2]
            ):
                st.session_state.last_processed_click = click_pair
                st.session_state.user_lat = click_lat
                st.session_state.user_lon = click_lon
                st.session_state.lat_input = click_lat
                st.session_state.lon_input = click_lon
                st.session_state.district_selector = CUSTOM_LOCATION_LABEL
                st.rerun()


with tab_analytics:
    chart_col1, chart_col2 = st.columns(2, gap="medium")

    with chart_col1:
        with st.container(border=True, height="stretch"):
            st.markdown("**Road network safety breakdown**")
            st.caption("Segment count and total mapped length by flood classification.")
            safe_km = round(sum(r.length_km for r in roads if r.status == "SAFE"), 1)
            risky_km = round(sum(r.length_km for r in roads if r.status == "RISKY"), 1)
            blocked_km = round(sum(r.length_km for r in roads if r.status == "BLOCKED"), 1)

            road_df = pd.DataFrame(
                {
                    "Status": ["Safe", "Risky", "Blocked"],
                    "Segments": [
                        road_impact["safe_roads"],
                        road_impact["risky_roads"],
                        road_impact["blocked_roads"],
                    ],
                    "Length (km)": [safe_km, risky_km, blocked_km],
                }
            )
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                    "legend": {"top": 0},
                    "grid": {"left": "4%", "right": "4%", "bottom": "6%", "containLabel": True},
                    "dataset": {"source": road_df},
                    "xAxis": {"type": "category"},
                    "yAxis": [
                        {"type": "value", "name": "Segments"},
                        {"type": "value", "name": "Length (km)"},
                    ],
                    "series": [
                        {
                            "type": "bar",
                            "name": "Segments",
                            "yAxisIndex": 0,
                            "encode": {"x": "Status", "y": "Segments"},
                        },
                        {
                            "type": "bar",
                            "name": "Length (km)",
                            "yAxisIndex": 1,
                            "encode": {"x": "Status", "y": "Length (km)"},
                        },
                    ],
                },
                height=300,
                key="road_safety_chart",
                alt=f"Road safety breakdown: {road_impact['safe_roads']} safe, {road_impact['risky_roads']} risky, {road_impact['blocked_roads']} blocked segments",
            )

    with chart_col2:
        with st.container(border=True, height="stretch"):
            st.markdown("**Shelter reachability & capacity**")
            st.caption("Count and total person capacity of reachable vs. cut-off shelters.")
            route_lookup = {r.shelter_id: r for r in all_routes}
            reach_shelters = [
                s for s in shelters if (route_lookup.get(s.id) and route_lookup[s.id].is_reachable)
            ]
            unreach_shelters = [
                s for s in shelters if not (route_lookup.get(s.id) and route_lookup[s.id].is_reachable)
            ]

            shelter_summary_df = pd.DataFrame(
                {
                    "Status": ["Reachable", "Unreachable"],
                    "Shelters": [len(reach_shelters), len(unreach_shelters)],
                    "Total capacity": [
                        sum(s.capacity for s in reach_shelters),
                        sum(s.capacity for s in unreach_shelters),
                    ],
                }
            )
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                    "legend": {"top": 0},
                    "grid": {"left": "4%", "right": "4%", "bottom": "6%", "containLabel": True},
                    "dataset": {"source": shelter_summary_df},
                    "xAxis": {"type": "category"},
                    "yAxis": [
                        {"type": "value", "name": "Shelters"},
                        {"type": "value", "name": "Capacity"},
                    ],
                    "series": [
                        {
                            "type": "bar",
                            "name": "Shelters",
                            "yAxisIndex": 0,
                            "encode": {"x": "Status", "y": "Shelters"},
                        },
                        {
                            "type": "bar",
                            "name": "Total capacity",
                            "yAxisIndex": 1,
                            "encode": {"x": "Status", "y": "Total capacity"},
                        },
                    ],
                },
                height=300,
                key="shelter_capacity_chart",
                alt=f"Shelter status: {len(reach_shelters)} reachable and {len(unreach_shelters)} unreachable shelters",
            )

    with st.container(border=True):
        st.markdown("**Rainfall-to-inundation sensitivity curve**")
        st.caption(
            "Statewide inundated and severe-risk area across rainfall levels at your current temperature, humidity, and wind settings."
        )
        curve_df = _cached_sensitivity_curve(
            sim_engine, terrain_grid, sim_temp, sim_hum, sim_wind
        )
        nearest_step = str(min([0, 40, 80, 120, 160, 200, 250, 300, 350], key=lambda v: abs(v - sim_rain)))

        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "legend": {"top": 0},
                "grid": {"left": "4%", "right": "4%", "bottom": "8%", "containLabel": True},
                "dataset": {"source": curve_df},
                "xAxis": {"type": "category", "name": "Rainfall (mm)", "nameLocation": "middle", "nameGap": 26},
                "yAxis": {"type": "value", "name": "Area (km²)"},
                "series": [
                    {
                        "type": "line",
                        "name": "Inundated area (km²)",
                        "smooth": True,
                        "areaStyle": {"opacity": 0.18},
                        "encode": {"x": "Rainfall (mm)", "y": "Inundated area (km²)"},
                        "markLine": {
                            "symbol": "none",
                            "label": {"formatter": f"Active ({sim_rain:.0f} mm)"},
                            "data": [{"xAxis": nearest_step}],
                        },
                    },
                    {
                        "type": "line",
                        "name": "Severe risk area (km²)",
                        "smooth": True,
                        "areaStyle": {"opacity": 0.14},
                        "encode": {"x": "Rainfall (mm)", "y": "Severe risk area (km²)"},
                    },
                ],
            },
            height=340,
            key="rainfall_sensitivity_chart",
            alt="Statewide inundated area and severe risk area rising sharply above the 40 mm rainfall runoff threshold",
        )


with tab_shelters:
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            shelter_filter = st.segmented_control(
                "Shelter reachability filter",
                options=["All", "Reachable", "Unreachable"],
                default="All",
                required=True,
                label_visibility="collapsed",
                key="shelter_status_filter",
            )
            shelter_query = st.text_input(
                "Search shelters",
                type="search",
                placeholder="Search by shelter name, ID, or category…",
                label_visibility="collapsed",
                key="shelter_search",
            )

        route_map = {r.shelter_id: r for r in all_routes}
        shelter_rows = []
        for s in shelters:
            r = route_map.get(s.id)
            is_r = r.is_reachable if r else False
            shelter_rows.append(
                {
                    "ID": s.id,
                    "Name": s.name,
                    "Category": s.category,
                    "Capacity": int(s.capacity),
                    "Ground elev (m)": float(s.elevation_m),
                    "Site depth (m)": float(s.ground_water_depth_m),
                    "Status": "Reachable" if is_r else "Unreachable",
                    "Distance (km)": round(float(r.total_distance_km), 2) if (r and is_r) else None,
                    "Est. time (min)": round(float(r.estimated_time_mins), 0) if (r and is_r) else None,
                    "Route risk": r.route_risk_level.title() if (r and is_r) else "Blocked",
                    "Access notes": (r.unreachable_reason if (r and not is_r) else "Passable") or "Passable",
                }
            )

        df_shelters = pd.DataFrame(shelter_rows)
        if shelter_filter != "All":
            df_shelters = df_shelters[df_shelters["Status"] == shelter_filter]
        if shelter_query.strip():
            q = shelter_query.strip().lower()
            df_shelters = df_shelters[
                df_shelters["Name"].str.lower().str.contains(q, na=False)
                | df_shelters["ID"].str.lower().str.contains(q, na=False)
                | df_shelters["Category"].str.lower().str.contains(q, na=False)
            ]

        st.dataframe(
            df_shelters,
            hide_index=True,
            width="stretch",
            column_config={
                "ID": st.column_config.TextColumn("ID", width="small"),
                "Name": st.column_config.TextColumn("Shelter name", pinned=True),
                "Capacity": st.column_config.NumberColumn("Capacity", format="%,d"),
                "Ground elev (m)": st.column_config.NumberColumn("Elev (m)", format="%.1f"),
                "Site depth (m)": st.column_config.NumberColumn("Site depth (m)", format="%.2f"),
                "Distance (km)": st.column_config.NumberColumn("Distance (km)", format="%.2f"),
                "Est. time (min)": st.column_config.NumberColumn("Time (min)", format="%.0f"),
            },
            alt="Designated flood shelters with reachability, capacity, elevation, and route estimates",
        )


with tab_notes:
    st.warning(
        "This dashboard is a simplified rule-based prototype. It does not train on historical flood events, accumulate rainfall over time, or reflect live road closures and emergency-service orders.",
        title="Important prototype notice",
        icon=":material/warning:",
    )
    notes_col1, notes_col2 = st.columns(2, gap="medium")
    with notes_col1:
        with st.container(border=True, height="stretch"):
            st.markdown("**Hydrological & terrain rules**")
            st.markdown(
                """
                - **Grid resolution:** Copernicus GLO-90 DEM resampled to `160 × 220` cells across Assam.
                - **Overland runoff:** Rainfall ≤ `40 mm` produces no overland runoff; runoff scales up to `300 mm` and tapers across a `22 km` river proximity buffer.
                - **Permanent channels:** Grid cells within `1.5–5.5 km` of configured river centerlines keep a `1.8 m` baseline channel depth on the total-depth map.
                """
            )
    with notes_col2:
        with st.container(border=True, height="stretch"):
            st.markdown("**Road & evacuation routing rules**")
            st.markdown(
                """
                - **Road classification:** Safe (`< 0.15 m`), Risky (`0.15–0.40 m`), Blocked (`≥ 0.40 m`) after subtracting road/bridge embankment allowances.
                - **Shelter access:** Sites exceeding `0.40 m` overland depth are marked closed.
                - **Graph search:** Directed NetworkX Dijkstra pathfinding at `30 km/h` average speed, excluding blocked segments and weighting risky segments at `3.5×`.
                """
            )
