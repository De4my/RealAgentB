"""
Backend module for bus breakdown analysis and replacement logic.
Handles LLM integration, bus matching algorithms, and data utilities.
"""
import http
import ssl
import certifi
import os
import openrouteservice
import random as rand

os.environ['SSL_CERT_FILE'] = certifi.where()
os.environ['REQUESTS_CA_BUNDLE'] = certifi.where()

import pandas as pd
import requests
import random
import zipfile
import io
import numpy as np
from datetime import datetime
import streamlit as st

from google.transit import gtfs_realtime_pb2
from google.protobuf.json_format import MessageToDict
from langchain_openai import ChatOpenAI

client = openrouteservice.Client(
    key="5b3ce3597851110001cf624833a4fa1e81bc489086625844b46df18c" 
)


# ----------------------------
# CONSTANTS & LLM SETUP
# ----------------------------
BUS_CAPACITY = 40

def initialize_llm():
    """Initialize DeepSeek LLM for analysis."""
    return ChatOpenAI(
        model="deepseek-chat",
        base_url="https://api.deepseek.com",
        api_key=st.secrets["DEEPSEEK_API_KEY"],
        temperature=0,
        max_tokens=500
    )

# ----------------------------
# DATA LOADING FUNCTIONS
# ----------------------------
@st.cache_data(ttl=3600)
def load_gtfs_static():
    """Load static GTFS data from API."""
    url = "https://api.data.gov.my/gtfs-static/prasarana?category=rapid-bus-kl"
    try:
        session = requests.Session()
        adapter = requests.adapters.HTTPAdapter(
            max_retries=requests.adapters.Retry(
                total=5, backoff_factor=1, status_forcelist=[500, 502, 503, 504]
            )
        )
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        response = session.get(url, timeout=90, verify=certifi.where())
        response.raise_for_status()
        z = zipfile.ZipFile(io.BytesIO(response.content))
        shapes = pd.read_csv(z.open("shapes.txt"))
        trips = pd.read_csv(z.open("trips.txt"))
        stops = pd.read_csv(z.open("stops.txt"))
        stop_times = pd.read_csv(z.open("stop_times.txt"))
        return shapes, trips, stops, stop_times
    except Exception as e:
        st.error(f"Error loading GTFS static: {e}")
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()


@st.cache_data(ttl=3600)
def preprocess_merged_stop_times(_stop_times, _stops):
    """Preprocess and merge stop times with stop data."""
    if _stop_times.empty or _stops.empty:
        return pd.DataFrame()
    return _stop_times.merge(_stops, on='stop_id', how='left')


def fetch_realtime_data():
    """Fetch real-time vehicle position data from API."""
    URL = "https://api.data.gov.my/gtfs-realtime/vehicle-position/prasarana?category=rapid-bus-kl"
    try:
        session = requests.Session()
        adapter = requests.adapters.HTTPAdapter(
            max_retries=requests.adapters.Retry(
                total=5, backoff_factor=1, status_forcelist=[500, 502, 503, 504]
            )
        )
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        feed = gtfs_realtime_pb2.FeedMessage()
        response = session.get(URL, timeout=30, verify=certifi.where())
        response.raise_for_status()
        feed.ParseFromString(response.content)
        vehicle_positions = [
            MessageToDict(entity.vehicle)
            for entity in feed.entity
            if entity.HasField("vehicle")
        ]
        if not vehicle_positions:
            st.info("ℹ️ Live feed empty. Showing demo data.")
            # return generate_mock_data()
        df = pd.json_normalize(vehicle_positions)
        df["bus_id"] = df["vehicle.id"].astype(str).str.strip().str.upper()
        df["route_id"] = df["trip.routeId"].astype(str).str.strip().str.replace(r'\.0$', '', regex=True)
        df["lat"] = df["position.latitude"]
        df["lon"] = df["position.longitude"]
        df = df.dropna(subset=["lat", "lon"])
        return df
    except Exception as e:
        st.warning(f"⚠️ Could not fetch live data ({e}). Showing demo data.")
        return pd.DataFrame()


# ----------------------------
# DATA UTILITY FUNCTIONS
# ----------------------------
def get_occupancy_label(p):
    """Get occupancy label based on passenger count."""
    if p < 10:
        return "Low"
    elif p < 25:
        return "Moderate"
    elif p < 35:
        return "High"
    else:
        return "Very High"


def add_synthetic_passenger_data(df):
    """Add synthetic passenger data based on time of day."""
    current_hour = datetime.now().hour
    if 7 <= current_hour <= 9 or 17 <= current_hour <= 19:
        min_p, max_p = 15, 30
    else:
        min_p, max_p = 3, 15
    passengers = []
    for bus_id in df["bus_id"]:
        if bus_id not in st.session_state.passenger_data:
            st.session_state.passenger_data[bus_id] = random.randint(min_p, max_p)
        passengers.append(st.session_state.passenger_data[bus_id])
    df["passengers"] = passengers
    df["occupancy"] = df["passengers"].apply(get_occupancy_label)
    return df


def apply_overrides(df):
    """Apply location and passenger overrides for replacement buses."""
    for repl_bus_id, override in st.session_state.replacement_overrides.items():
        mask = df["bus_id"] == repl_bus_id
        if mask.any():
            df.loc[mask, "lat"] = override["lat"]
            df.loc[mask, "lon"] = override["lon"]
            df.loc[mask, "passengers"] = override["passengers"]
            df.loc[mask, "occupancy"] = override["occupancy"]
    return df


# ----------------------------
# ROUTE & STOP FUNCTIONS
# ----------------------------
def get_route_path(route_id, shapes, trips):
    """Get the geographic path for a route."""
    if not route_id or shapes.empty or trips.empty:
        return None
    trip_shapes = trips[trips['route_id'] == route_id]['shape_id'].unique()
    if len(trip_shapes) == 0:
        return None
    shape_coords = shapes[shapes['shape_id'] == trip_shapes[0]].sort_values('shape_pt_sequence')
    return shape_coords[['shape_pt_lat', 'shape_pt_lon']].values.tolist()


def get_stops_along_route(route_id, breakdown_lat, breakdown_lon):
    """Get stops ahead of the breakdown point on the route."""
    try:
        route_trips = trips[trips['route_id'] == route_id]['trip_id'].unique()
        if len(route_trips) == 0:
            return []
        trip_id = route_trips[0]
        trip_stop_times = stop_times[stop_times['trip_id'] == trip_id].sort_values('stop_sequence')
        route_stop_ids = trip_stop_times['stop_id'].tolist()
        route_stop_data = stops[stops['stop_id'].isin(route_stop_ids)].copy()
        ordered = trip_stop_times.merge(route_stop_data, on='stop_id', how='left').dropna(subset=['stop_lat', 'stop_lon'])
        ordered['dist'] = np.sqrt(
            (ordered['stop_lat'] - breakdown_lat)**2 +
            (ordered['stop_lon'] - breakdown_lon)**2
        )
        if ordered.empty:
            return []
        nearest_idx = ordered['dist'].idxmin()
        nearest_pos = ordered.index.get_loc(nearest_idx)
        ahead = ordered.iloc[nearest_pos + 1:]
        return ahead[['stop_id', 'stop_name', 'stop_lat', 'stop_lon']].drop_duplicates('stop_id').to_dict('records')
    except Exception:
        return []


def get_nearest_stop(lat, lon, route_id, trips, stops, stop_times):
    """Get the nearest stop to a location on a specific route."""
    try:
        route_trips = trips[trips['route_id'] == route_id]['trip_id'].unique()
        if len(route_trips) == 0:
            return None, None, None
        route_stop_times = stop_times[stop_times['trip_id'].isin(route_trips)]
        route_stop_ids = route_stop_times['stop_id'].unique()
        route_stops = stops[stops['stop_id'].isin(route_stop_ids)].copy()
        if route_stops.empty:
            return None, None, None
        route_stops['dist'] = np.sqrt(
            (route_stops['stop_lat'] - lat)**2 +
            (route_stops['stop_lon'] - lon)**2
        )
        nearest = route_stops.loc[route_stops['dist'].idxmin()]
        return (
            nearest.get('stop_name', 'Unknown Stop'),
            float(nearest['stop_lat']),
            float(nearest['stop_lon'])
        )
    except Exception:
        return None, None, None
    
@st.cache_data(ttl=3600)
def get_route(start, end):
    try:
        coords = [(start[1], start[0]), (end[1], end[0])]

        route = client.directions(
            coordinates=coords,
            profile='driving-car',
            format='geojson'
        )

        feature = route["features"][0]

        geometry = feature["geometry"]["coordinates"]

        distance = feature["properties"]["summary"]["distance"]

        return geometry, distance

    except Exception as e:
        print("ORS Error:", e)
        return None, float("inf")
    
def find_currentNext(lat, lon, route_id):

    try:

        stopAPI = (
            f"http://127.0.0.1:8000/get-full-stopBus"
            f"?route_id={route_id}"
            f"&stop_lat={lat}"
            f"&stop_lon={lon}"
        )

        response = requests.get(stopAPI, timeout=10)

        if response.status_code != 200:
            return []

        data = response.json()

        remaining_stops = data.get("remaining_stops", [])

        from collections import defaultdict

        grouped = defaultdict(list)

        for stop in remaining_stops:
            grouped[stop["stop_sequence"]].append(stop)

        final_stops = []

        for seq, candidates in grouped.items():

            # ONLY ONE STOP
            # NO NEED ORS
            if len(candidates) == 1:

                stop = candidates[0].copy()

                stop["road_distance"] = 0
                stop["path"] = None

                final_stops.append(stop)

            # DUPLICATE STOP SEQUENCE
            # USE ORS HERE ONLY
            else:

                best_stop = None
                best_distance = float("inf")

                for stop in candidates:

                    geometry, dist = get_route(
                        (lat, lon),
                        (stop["stop_lat"], stop["stop_lon"])
                    )

                    if dist < best_distance:

                        best_distance = dist

                        best_stop = stop.copy()

                        best_stop["path"] = geometry
                        best_stop["road_distance"] = dist

                if best_stop:
                    final_stops.append(best_stop)

        return sorted(final_stops, key=lambda x: x["stop_sequence"])

    except Exception as e:
        print("API Error:", e)
        return []
    
# def possible_route(lat,lon, route_id):
#     """Check if the stop get from currentNext function is part of the route or not, and join all station together as one line."""

def find_common_stops(route_id, stop_id):
    try:
        commonAPI = (
            f"http://127.0.0.1:8000/get-common-stops"
            f"?route_id={route_id}"
            f"&stop_id={stop_id}"
        )

        response = requests.get(commonAPI, timeout=10)

        if response.status_code != 200:
            return []

        data = response.json()

        return data

    except Exception as e:
        print("API Error:", e)
        return []


def get_logData(date):
    try:
        logAPI = (
            f"http://127.0.0.1:8000/get-logData"
            f"?date={date}"
        )
        response = requests.get(logAPI, timeout=10)

        if response.status_code != 200:
            return []

        data = response.json()

        return data

    except Exception as e:
        print("API Error:", e)
        return []


def find_closest_idx_py(path, lat, lon):
    """Find closest index on a path to a given coordinate."""
    if not path:
        return 0
    min_dist = float('inf')
    min_idx = 0
    for i, (plat, plon) in enumerate(path):
        d = (plat - lat)**2 + (plon - lon)**2
        if d < min_dist:
            min_dist = d
            min_idx = i
    return min_idx

def get_tomtom_route(from_lat, from_lon, to_lat, to_lon, api_key):
    """Get road-accurate route path + ETA + traffic from TomTom."""
    url = (
        f"https://api.tomtom.com/routing/1/calculateRoute/"
        f"{from_lat},{from_lon}:{to_lat},{to_lon}/json"
        f"?key={api_key}&routeType=fastest&traffic=true"
    )
    try:
        resp = requests.get(url, timeout=10, verify=certifi.where())
        resp.raise_for_status()
        data = resp.json()
        summary = data["routes"][0]["summary"]
        points = data["routes"][0]["legs"][0]["points"]
        eta_sec = summary["travelTimeInSeconds"]
        delay_sec = summary.get("trafficDelayInSeconds", 0)
        distance_m = summary["lengthInMeters"]

        if delay_sec >= 300:
            traffic_status = "🔴 Heavy"
        elif delay_sec >= 60:
            traffic_status = "🟡 Moderate"
        else:
            traffic_status = "🟢 Clear"

        return {
            "path": [[p["latitude"], p["longitude"]] for p in points],
            "eta_seconds": eta_sec,
            "eta_minutes": round(eta_sec / 60, 1),
            "delay_seconds": delay_sec,
            "delay_minutes": round(delay_sec / 60, 1),
            "distance_m": distance_m,
            "distance_km": round(distance_m / 1000, 2),
            "traffic_status": traffic_status,
        }
    except Exception:
        return {
            "path": [[from_lat, from_lon], [to_lat, to_lon]],
            "eta_seconds": None,
            "eta_minutes": None,
            "delay_seconds": 0,
            "delay_minutes": 0,
            "distance_m": None,
            "distance_km": None,
            "traffic_status": "⚪ Unknown",
        }

# ----------------------------
# BUS MATCHING FUNCTIONS
# ----------------------------
def find_buses_near_route(breakdown_lat, breakdown_lon, df_rt, radius=5.0):
    """Find buses within road distance radius (km) using TomTom Routing."""
    api_key = st.secrets.get("TOMTOM_API_KEY", "")
    nearby_buses = []

    for _, bus in df_rt.iterrows():
        route_id = bus.get("route_id")
        bus_id = bus.get("bus_id")
        bus_lat = bus.get("lat")
        bus_lon = bus.get("lon")
        if not route_id or not bus_id:
            continue
        try:
            bus_lat = float(bus_lat)
            bus_lon = float(bus_lon)
        except (TypeError, ValueError):
            continue

        # Euclidean pre-filter — skip buses obviously too far
        # avoids unnecessary TomTom calls
        rough_dist = np.sqrt((bus_lat - breakdown_lat)**2 + (bus_lon - breakdown_lon)**2) * 111
        if rough_dist > radius * 2:
            continue

        # Use TomTom for actual road distance
        if api_key:
            route_info = get_tomtom_route(bus_lat, bus_lon, breakdown_lat, breakdown_lon, api_key)
            road_dist_km = route_info["distance_km"] if route_info["distance_km"] else rough_dist
        else:
            road_dist_km = rough_dist

        if road_dist_km <= radius:
            nearby_buses.append({
                "bus_id": str(bus_id).upper(),
                "route_id": str(route_id),
                "min_distance": road_dist_km / 111,  # convert back for compatibility
                "road_dist_km": road_dist_km,
                "bus_lat": bus_lat,
                "bus_lon": bus_lon
            })

    return pd.DataFrame(nearby_buses) if nearby_buses else pd.DataFrame()


def does_route_serve_destination(route_id, dest_lat, dest_lon, shapes, trips, threshold_deg=0.02):
    """Check if a route's shape passes within ~2km of the destination."""
    if not dest_lat or not dest_lon or shapes.empty or trips.empty:
        return False
    try:
        cand_trip_shapes = trips[trips['route_id'] == route_id]['shape_id'].unique()
        if len(cand_trip_shapes) == 0:
            return False
        shape_coords = shapes[shapes['shape_id'] == cand_trip_shapes[0]]
        if shape_coords.empty:
            return False
        dist_to_dest = np.sqrt(
            (shape_coords['shape_pt_lat'] - dest_lat)**2 +
            (shape_coords['shape_pt_lon'] - dest_lon)**2
        ).min()
        return dist_to_dest <= threshold_deg
    except Exception:
        return False
    
def generate_destination_splits_auto(remaining_stops, total_passengers):

    if not remaining_stops:
        return []

    num_stops = len(remaining_stops)

    # 1. decide number of groups (1 → num_stops)
    num_groups = rand.randint(1, min(num_stops, total_passengers))

    # 2. create random split of passengers into groups
    # ensure each group has at least 1 passenger
    cuts = sorted(rand.sample(range(1, total_passengers), num_groups - 1))

    groups = []
    prev = 0
    for c in cuts:
        groups.append(c - prev)
        prev = c
    groups.append(total_passengers - prev)

    # 3. assign groups to stops (sequential or shuffled)
    stops = remaining_stops[:]
    rand.shuffle(stops)

    splits = []

    for i in range(len(groups)):
        stop = stops[i]

        splits.append({
            "stop_name": stop["stop_name"],
            "passengers": groups[i],
            "stop_lat": stop["stop_lat"],
            "stop_lon": stop["stop_lon"],
            "stop_sequence": stop["stop_sequence"],
            "path": stop.get("path")
        })

    return splits

def find_replacement_buses_by_destination(problem_bus_id, df, destination_splits, shapes, trips, stops, stop_times, radius=5.0):
    """Find replacement buses for each passenger destination."""
    problem_bus = df[df["bus_id"] == problem_bus_id]
    if problem_bus.empty:
        return []

    breakdown_lat = float(problem_bus["lat"].iloc[0])
    breakdown_lon = float(problem_bus["lon"].iloc[0])
    problem_route = str(problem_bus["route_id"].iloc[0]).strip()
    if problem_route.endswith(".0"):
        problem_route = problem_route[:-2]

    excluded_flat = set()
    for v in st.session_state.replaced_buses.values():
        if isinstance(v, list):
            excluded_flat.update(v)
        else:
            excluded_flat.add(v)
    excluded_flat |= st.session_state.confirmed_replacements
    excluded_flat.add(problem_bus_id)

    df_candidates = df[~df["bus_id"].isin(excluded_flat)].copy()

    nearby = find_buses_near_route(breakdown_lat, breakdown_lon, df_candidates, radius)
    if nearby.empty:
        same_route_pool = df_candidates[df_candidates["route_id"].astype(str) == str(problem_route)].copy()
        if same_route_pool.empty:
            same_route_pool = df_candidates.copy()
        same_route_pool["_dist"] = np.sqrt(
            (same_route_pool["lat"] - breakdown_lat)**2 +
            (same_route_pool["lon"] - breakdown_lon)**2
        )
        closest = same_route_pool.nsmallest(3, "_dist")
        nearby = pd.DataFrame([{
            "bus_id": row["bus_id"],
            "route_id": str(row["route_id"]),
            "min_distance": row["_dist"],
            "bus_lat": row["lat"],
            "bus_lon": row["lon"],
        } for _, row in closest.iterrows()])

    nearby = nearby.merge(df[["bus_id", "passengers"]], on="bus_id", how="left")
    nearby["passengers"] = nearby["passengers"].fillna(5).astype(int)
    nearby["available_seats"] = BUS_CAPACITY - nearby["passengers"]
    nearby = nearby[nearby["available_seats"] > 0].copy()
    nearby["clean_route"] = nearby["route_id"].astype(str).str.strip().str.replace(r'\.0$', '', regex=True)

    same_route = nearby[nearby["clean_route"] == problem_route]
    other_route = nearby[nearby["clean_route"] != problem_route]

    if same_route.empty:
        nearby_priority = other_route.sort_values("min_distance").reset_index(drop=True)
    else:
        nearby_priority = pd.concat([
            same_route.sort_values("min_distance"),
            other_route.sort_values("min_distance")
        ]).reset_index(drop=True)

    results = []
    used_buses = set()

    for dest in destination_splits:
        dest_stop_name = dest["stop_name"]
        dest_pax = int(dest["passengers"])
        dest_lat = dest.get("stop_lat")
        dest_lon = dest.get("stop_lon")
        remaining = dest_pax

        for _, candidate in nearby_priority.iterrows():
            if remaining <= 0:
                break
            cand_bus_id = candidate["bus_id"]
            if cand_bus_id in used_buses:
                continue

            cand_route = candidate["clean_route"]
            is_same_route = (cand_route == problem_route)

            if is_same_route:
                route_passes = True
            else:
                common_stops = find_common_stops(problem_route, str(int(dest_lat)) if dest_lat else "")
                shared_routes = [s["shared_route"] for s in common_stops]
                
                if cand_route in shared_routes:
                    route_passes = True
                else:
                    route_passes = does_route_serve_destination(
                        candidate["route_id"], dest_lat, dest_lon, shapes, trips, threshold_deg=0.02
                    )

            if not route_passes:
                continue

            absorb = min(int(candidate["available_seats"]), remaining)

            api_key = st.secrets.get("TOMTOM_API_KEY", "")
            tomtom_to_pickup = get_tomtom_route(
                candidate["bus_lat"], candidate["bus_lon"],
                breakdown_lat, breakdown_lon,
                api_key
            ) if api_key else None

            tomtom_to_dest = get_tomtom_route(
                breakdown_lat, breakdown_lon,
                dest_lat, dest_lon,
                api_key
            ) if (api_key and dest_lat and dest_lon) else None

            results.append({
                "type": "bus",
                "replacement_bus_id": cand_bus_id,
                "replacement_route": candidate['route_id'],
                "same_route": is_same_route,
                "destination_stop": dest_stop_name,
                "destination_lat": dest_lat,
                "destination_lon": dest_lon,
                "passengers_to_absorb": absorb,
                "current_passengers": int(candidate["passengers"]),
                "passengers_after": int(candidate["passengers"]) + absorb,
                "available_seats": int(candidate["available_seats"]),
                "min_distance": candidate["min_distance"],
                "bus_lat": candidate["bus_lat"],
                "bus_lon": candidate["bus_lon"],
                "eta_to_pickup_min": tomtom_to_pickup["eta_minutes"] if tomtom_to_pickup else None,
                "eta_to_dest_min": tomtom_to_dest["eta_minutes"] if tomtom_to_dest else None,
                "delay_to_pickup_min": tomtom_to_pickup["delay_minutes"] if tomtom_to_pickup else 0,
                "traffic_to_pickup": tomtom_to_pickup["traffic_status"] if tomtom_to_pickup else "⚪ Unknown",
                "traffic_to_dest": tomtom_to_dest["traffic_status"] if tomtom_to_dest else "⚪ Unknown",
                "distance_to_pickup_km": tomtom_to_pickup["distance_km"] if tomtom_to_pickup else None,
                "path_to_pickup": tomtom_to_pickup["path"] if tomtom_to_pickup else None,
                "path_to_dest": tomtom_to_dest["path"] if tomtom_to_dest else None,
            })
            remaining -= absorb
            used_buses.add(cand_bus_id)

        if remaining > 0:
            results.append({
                "type": "stranded",
                "replacement_bus_id": None,
                "replacement_route": None,
                "same_route": False,
                "destination_stop": dest_stop_name,
                "destination_lat": dest_lat,
                "destination_lon": dest_lon,
                "passengers_to_absorb": 0,
                "current_passengers": 0,
                "passengers_after": 0,
                "available_seats": 0,
                "min_distance": None,
                "bus_lat": None,
                "bus_lon": None,
                "stranded": remaining,
            })

    return results


# ----------------------------
# LLM ANALYSIS FUNCTIONS
# ----------------------------
def analyze_and_backup_combined(bus_id, df, dispatch_results, stop_name, problem_route, llm):
    """Use LLM to analyze the dispatch plan and generate backup suggestions."""
    bus_df = df[df["bus_id"] == bus_id]
    if bus_df.empty:
        return "Bus not found.", ["Deploy reserve bus from depot.", "Redirect nearest off-route bus.", "Notify via stop announcement system."]

    lat = bus_df["lat"].iloc[0]
    lon = bus_df["lon"].iloc[0]
    occupancy = bus_df["occupancy"].iloc[0]
    total_pax = int(bus_df["passengers"].iloc[0])

    dispatch_lines = ""
    total_stranded = 0
    for r in dispatch_results:
        if r["type"] == "bus" and r.get("replacement_bus_id"):
            same = "same route" if r["same_route"] else "different route (confirmed passes destination)"
            dispatch_lines += f"- Bus {r['replacement_bus_id']} ({same}) → {r['passengers_to_absorb']} pax to {r['destination_stop']}\n"
        elif r["type"] == "stranded":
            total_stranded += r.get("stranded", 0)
            dispatch_lines += f"- ⚠️ {r['stranded']} pax to {r['destination_stop']} — NO suitable bus found\n"

    checkpoint = f"Passengers wait at: {stop_name}" if stop_name else "Nearest stop checkpoint"

    prompt = (
        f"Bus {bus_id} on route {problem_route} broke down at lat={lat:.4f}, lon={lon:.4f}.\n"
        f"Total stranded: {total_pax} passengers ({occupancy} occupancy).\n"
        f"{checkpoint}\n\n"
        f"Dispatch plan (only buses whose routes actually serve the destination are used):\n{dispatch_lines}\n"
        f"Total still stranded: {total_stranded}\n\n"
        f"Reply in EXACTLY this format:\n\n"
        f"ANALYSIS: [4-5 sentences: state breakdown and route, where passengers wait, which buses are dispatched and why they are suitable, how many remain stranded]\n"
        f"BACKUP1: [max 12 words]\n"
        f"BACKUP2: [max 12 words]\n"
        f"BACKUP3: [max 12 words]"
    )

    default_backups = [
        "Deploy reserve bus from depot immediately.",
        "Redirect nearest same-route bus to checkpoint.",
        "Notify passengers via stop announcement system."
    ]

    try:
        response = llm.invoke(prompt)
        content = response.content
        analysis = ""
        backups = default_backups[:]
        for line in content.split("\n"):
            line = line.strip()
            if line.startswith("ANALYSIS:"):
                analysis = line.replace("ANALYSIS:", "").strip()
            elif line.startswith("BACKUP1:"):
                backups[0] = line.replace("BACKUP1:", "").strip()
            elif line.startswith("BACKUP2:"):
                backups[1] = line.replace("BACKUP2:", "").strip()
            elif line.startswith("BACKUP3:"):
                backups[2] = line.replace("BACKUP3:", "").strip()
        if not analysis:
            analysis = content.strip()
        return analysis, backups
    except Exception as e:
        return f"AI Analysis failed: {e}", default_backups
