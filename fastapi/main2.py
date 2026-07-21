from fastapi import FastAPI
from databases import Database
from google.transit import gtfs_realtime_pb2
from fastapi_utils.tasks import repeat_every
import requests
from datetime import datetime
import pandas as pd
import asyncio
from apscheduler.schedulers.background import BackgroundScheduler

# 1. Instantiate the scheduler
scheduler = BackgroundScheduler()

app = FastAPI(swagger_ui_parameters={"syntaxHighlight": {"theme": "obsidian"}})

database = Database("sqlite:///rapidkl.db")

TOMTOM_API_KEY = "noRgxXxBqNVnei2nLXeS6SG2fPT4wA51"


# =========================
# LIFECYCLE
# =========================
@app.on_event("startup")
async def startup():
    await database.connect()
    await scheduled_insert_live_data()  # IMPORTANT: activates scheduler
    await refresh_idle_buses()  # IMPORTANT: activates scheduler
    scheduler.start()


@app.on_event("shutdown")
async def shutdown():
    await database.disconnect()


# =========================
# CORE FUNCTIONS
# =========================
async def get_nearest_stop(route_id: str, lat: float, lon: float):
    query = """
    SELECT t.route_id, s.stop_id, s.stop_name, st.stop_sequence,
           s.stop_lat, s.stop_lon,
           (6371 * acos(
                cos(radians(:lat)) * cos(radians(s.stop_lat)) *
                cos(radians(s.stop_lon) - radians(:lon)) +
                sin(radians(:lat)) * sin(radians(s.stop_lat))
           )) AS distance
    FROM stop_times st
    JOIN trips t ON st.trip_id = t.trip_id
    JOIN stops s ON st.stop_id = s.stop_id
    WHERE t.route_id = :route_id
    ORDER BY distance ASC
    LIMIT 1
    """
    
    result = await database.fetch_one(
        query=query,
        values={"route_id": route_id, "lat": lat, "lon": lon}
    )
    return result


@app.get("/get-route-data")
async def fetch_data(route_id: str, stop_lat: float, stop_lon: float):
    result = await get_nearest_stop(route_id, stop_lat, stop_lon)
    return result

@app.get("/get-logData")
async def get_logData(date: str):
    query = """
    SELECT * from log_data ld 
    WHERE datetime LIKE :datetime
    """
    
    result = await database.fetch_all(
        query=query,
        values={"datetime": f"{date}%"}
    )
    return result

@app.get("/get-full-stopBus")
async def fetch_stopBus(route_id: str, stop_lat: float, stop_lon: float):

    nearest = await get_nearest_stop(route_id, stop_lat, stop_lon)

    if not nearest:
        return {"error": "No stop found"}

    stop_sequence = nearest["stop_sequence"] #this one just take the value of stop_sequence

    query = """
    SELECT DISTINCT s.stop_id,s.stop_name, st.stop_sequence, s.stop_lat, s.stop_lon, t.route_id
    FROM stop_times st
    JOIN trips t ON st.trip_id = t.trip_id
    JOIN stops s ON st.stop_id = s.stop_id
    WHERE t.route_id = :route_id
      AND st.stop_sequence > :stop_sequence
    ORDER BY st.stop_sequence
    """

    results = await database.fetch_all(
        query=query,
        values={"route_id": route_id, "stop_sequence": stop_sequence}
    )

    return {
        "nearest_stop": nearest,
        "remaining_stops": results
    }

def get_traffic_condition(stop_lat, stop_lon):
    url = f"https://api.tomtom.com/traffic/services/4/flowSegmentData/absolute/10/json?point={stop_lat},{stop_lon}&key={TOMTOM_API_KEY}"

    try:
        response = requests.get(url, timeout=10)

        if response.status_code != 200:
            return "unknown"

        data = response.json()
        flow = data.get("flowSegmentData", {})

        current = flow.get("currentSpeed", 0)
        free = flow.get("freeFlowSpeed", 0)

        if free == 0:
            return "unknown"

        congestion = (1 - current / free) * 100

        if congestion < 30:
            return "low"
        elif congestion < 70:
            return "medium"
        else:
            return "high"

    except:
        return "unknown"


def fetch_live_bus_data():
    URL = "https://api.data.gov.my/gtfs-realtime/vehicle-position/prasarana?category=rapid-bus-kl"

    try:
        response = requests.get(URL, timeout=10)

        if response.status_code != 200:
            return pd.DataFrame()

        feed = gtfs_realtime_pb2.FeedMessage()
        feed.ParseFromString(response.content)

        vehicles = []

        for entity in feed.entity:
            if entity.HasField("vehicle"):
                v = entity.vehicle

                vehicles.append({
                    "vehicle_id": v.vehicle.id if v.vehicle else "unknown",
                    "route_id": v.trip.route_id if v.trip else "unknown",
                    "lat": v.position.latitude,
                    "lon": v.position.longitude
                })

        return pd.DataFrame(vehicles)

    except:
        return pd.DataFrame()
    



# =========================
# SCHEDULED TASK
# =========================
@repeat_every(seconds=60, wait_first=True)
async def scheduled_insert_live_data():

    print("Running scheduled live insert...")

    # IMPORTANT: avoid blocking event loop
    live_df = await asyncio.to_thread(fetch_live_bus_data)

    if live_df.empty:
        print("No live data")
        return

    for _, row in live_df.iterrows():

        # traffic_condition = await asyncio.to_thread(
        #     get_traffic_condition,
        #     row["lat"],
        #     row["lon"]
        # )

        query = """
        INSERT INTO log_data (
            datetime,
            route_id,
            bus_id,
            lat,
            lon
        )
        VALUES (
            :datetime,
            :route_id,
            :bus_id,
            :stop_lat,
            :stop_lon
        )
        """

        try:
            await database.execute(
                query=query,
                values={
                    "datetime": datetime.now().isoformat(sep=" ", timespec="seconds"),
                    "route_id": row["route_id"],
                    "bus_id": row["vehicle_id"],
                    "stop_lat": row["lat"],
                    "stop_lon": row["lon"]
                  
                }
            )
        except Exception as e:
            print("INSERT ERROR:", e)

    print("Live data inserted successfully")

@app.get("/get-idle-buses")
async def get_idle_buses():
    query = """
    SELECT 
        bus_id,
        MIN(datetime) AS idle_start,
        MAX(datetime) AS idle_end,
        COUNT(*) AS idle_count
    FROM (
        SELECT 
            datetime,
            bus_id,
            ABS(lat - LAG(lat) OVER (PARTITION BY bus_id ORDER BY datetime)) +
            ABS(lon - LAG(lon) OVER (PARTITION BY bus_id ORDER BY datetime)) AS movement
        FROM log_data
        WHERE DATE(datetime) = DATE('now')
    )
    WHERE movement < 0.0001
    GROUP BY bus_id
    HAVING COUNT(*) >= 15
    ORDER BY idle_count DESC
    """
    results = await database.fetch_all(query=query)
    return results

@scheduler.scheduled_job("interval", minutes=15)
async def refresh_idle_buses():
    print("Refreshing idle buses data...")
    await get_idle_buses()