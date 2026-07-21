"""
Frontend module for bus breakdown monitoring system.
Handles Streamlit UI, map visualizations, and user interactions.
"""
import ssl
import certifi
import os

os.environ['SSL_CERT_FILE'] = certifi.where()
os.environ['REQUESTS_CA_BUNDLE'] = certifi.where()

import streamlit as st
import pandas as pd
import time
import random
import numpy as np

import streamlit.components.v1 as components

# Import backend functions and utilities
try:
    from Backend import (
        initialize_llm,
        load_gtfs_static,
        preprocess_merged_stop_times,
        fetch_realtime_data,
        add_synthetic_passenger_data,
        apply_overrides,
        get_occupancy_label,
        get_route_path,
        get_stops_along_route,
        get_nearest_stop,
        find_closest_idx_py,
        get_tomtom_route,
        find_replacement_buses_by_destination,
        analyze_and_backup_combined,
        find_currentNext,
        generate_destination_splits_auto,
        BUS_CAPACITY
    )
except ImportError:
    from Simulate5_Backend import (
        initialize_llm,
        load_gtfs_static,
        preprocess_merged_stop_times,
        fetch_realtime_data,
        add_synthetic_passenger_data,
        apply_overrides,
        get_occupancy_label,
        get_route_path,
        get_stops_along_route,
        get_nearest_stop,
        find_closest_idx_py,
        get_tomtom_route,
        find_replacement_buses_by_destination,
        analyze_and_backup_combined,
        find_currentNext,
        generate_destination_splits_auto,
        BUS_CAPACITY
    )

# ----------------------------
# MAP & VISUALIZATION FUNCTIONS
# ----------------------------
def render_solution_flowchart_destination(bus_id, df, dispatch_results, stop_name, problem_route, backup_suggestions=None):
    """Render dispatch summary flowchart using HTML components."""
    bus_info = df[df["bus_id"] == bus_id].iloc[0]
    pax = int(bus_info["passengers"])
    occ = bus_info["occupancy"]
    total_stranded = sum(r.get("stranded", 0) for r in dispatch_results if r["type"] == "stranded")
    all_accommodated = total_stranded == 0

    dispatch_cards_html = ""
    for i, r in enumerate(dispatch_results):
        divider = '<div style="border-top:0.5px solid #e0e0e0;margin:8px 0;"></div>' if i > 0 else ""
        if r["type"] == "bus" and r.get("replacement_bus_id"):
            same_label = "Same route ✅" if r["same_route"] else "Different route (serves destination) ⚠️"
            dist_km = round(float(r['min_distance']) * 111, 2) if r['min_distance'] else "?"
            dispatch_cards_html += f"""
            {divider}
            <div style="margin-bottom:2px;">
              <div style="font-size:13px;font-weight:600;color:#1a1a1a;margin-bottom:4px;">
                🚌 {r['replacement_bus_id']}
                <span style="font-size:11px;font-weight:400;color:#555;margin-left:6px;">→ {r['passengers_to_absorb']} pax</span>
              </div>
              <div style="display:flex;flex-direction:column;gap:3px;">
                <div style="display:flex;align-items:flex-start;gap:6px;">
                  <span style="font-size:10px;font-weight:600;color:#888;min-width:70px;">Destination</span>
                  <span style="font-size:11px;color:#333;">🚏 {r['destination_stop']}</span>
                </div>
                <div style="display:flex;align-items:flex-start;gap:6px;">
                  <span style="font-size:10px;font-weight:600;color:#888;min-width:70px;">Route</span>
                  <span style="font-size:11px;color:#333;">{same_label} ({r['replacement_route']}), {dist_km} km away</span>
                </div>
                <div style="display:flex;align-items:flex-start;gap:6px;">
                  <span style="font-size:10px;font-weight:600;color:#888;min-width:70px;">Capacity</span>
                  <span style="font-size:11px;color:#333;">{r['passengers_after']}/{BUS_CAPACITY} after boarding</span>
                </div>
              </div>
            </div>
            """
        elif r["type"] == "stranded":
            dispatch_cards_html += f"""
            {divider}
            <div style="background:#fff3cd;border-radius:6px;padding:8px 10px;font-size:11px;color:#856404;">
              ⚠️ <b>{r.get('stranded',0)} pax</b> heading to <b>{r['destination_stop']}</b><br>
              <span style="font-size:10px;">No suitable bus found — manual intervention needed</span>
            </div>
            """

    badge_html = (
        f'<div style="margin-top:10px;background:{"#2d7a2d" if all_accommodated else "#c0392b"};'
        f'color:#fff;font-size:11px;font-weight:600;text-align:center;padding:6px 8px;border-radius:6px;">'
        f'{"✅ All " + str(pax) + " passengers accommodated" if all_accommodated else "⚠ " + str(total_stranded) + " passengers need manual intervention"}</div>'
    )

    checkpoint_text = f"Passengers wait at: <b>{stop_name}</b>" if stop_name else "Nearest stop checkpoint"
    fallback_suggestions = backup_suggestions or [
        "Deploy reserve bus from depot immediately.",
        "Redirect nearest same-route bus to checkpoint.",
        "Notify passengers via stop announcement system."
    ]
    suggestion_items = "".join([
        f'<div style="display:flex;align-items:flex-start;gap:6px;margin-bottom:4px;">'
        f'<div style="width:5px;height:5px;border-radius:50%;background:#4a9e1a;flex-shrink:0;margin-top:4px;"></div>'
        f'<span style="font-size:11px;color:#2a5208;">{s}</span></div>'
        for s in fallback_suggestions
    ])

    html = f"""
    <div style="font-family:'Segoe UI',sans-serif;padding:10px 6px;">
      <div style="font-size:13px;font-weight:600;color:#111;margin-bottom:12px;border-bottom:1px solid #e0e0e0;padding-bottom:8px;">📋 Dispatch Summary</div>
      <div style="background:#fff0f0;border:0.5px solid #f5b8b8;border-radius:8px;padding:12px 14px;">
        <div style="font-size:10px;font-weight:600;color:#a32d2d;text-transform:uppercase;">Problem bus</div>
        <div style="font-size:15px;font-weight:700;color:#501313;">{bus_id}</div>
        <div style="font-size:11px;color:#7a1f1f;margin-top:2px;">Route {problem_route} · {pax} pax · {occ}</div>
      </div>
      <div style="display:flex;justify-content:center;margin:4px 0;">
        <svg width="20" height="22"><line x1="10" y1="0" x2="10" y2="14" stroke="#aaa" stroke-width="1.5"/>
        <path d="M5 10 L10 18 L15 10" fill="none" stroke="#aaa" stroke-width="1.5"/></svg>
      </div>
      <div style="background:#f8f8f8;border:0.5px solid #ddd;border-radius:8px;padding:12px 14px;">
        <div style="font-size:10px;font-weight:600;color:#555;text-transform:uppercase;margin-bottom:8px;">Dispatch by Destination</div>
        {dispatch_cards_html}
      </div>
      <div style="display:flex;justify-content:center;margin:4px 0;">
        <svg width="20" height="22"><line x1="10" y1="0" x2="10" y2="14" stroke="#aaa" stroke-width="1.5"/>
        <path d="M5 10 L10 18 L15 10" fill="none" stroke="#aaa" stroke-width="1.5"/></svg>
      </div>
      <div style="background:#f0f7ea;border:0.5px solid #a8d080;border-radius:8px;padding:12px 14px;">
        <div style="font-size:10px;font-weight:600;color:#3a6e10;text-transform:uppercase;margin-bottom:6px;">Backup Plan</div>
        <div style="font-size:11px;color:#2a5208;margin-bottom:8px;">{checkpoint_text}</div>
        {suggestion_items}{badge_html}
      </div>
    </div>
    """
    components.html(html, height=680, scrolling=True)


def render_leaflet_animated_map_destination(df, problem_bus_id, dispatch_results, shapes, trips,
                                             stop_name=None, stop_lat=None, stop_lon=None):
    """Render animated Leaflet map showing bus dispatch and destinations."""
    tomtom_key = st.secrets.get("TOMTOM_API_KEY", "") 
    problem_df = df[df["bus_id"] == problem_bus_id]
    if problem_df.empty:
        st.error(f"Bus {problem_bus_id} not found")
        return

    problem = problem_df.iloc[0]
    prob_lat = float(problem["lat"])
    prob_lon = float(problem["lon"])
    prob_route = str(problem.get("route_id", ""))

    full_route_path = []
    if prob_route and not shapes.empty and not trips.empty:
        path = get_route_path(prob_route, shapes, trips)
        if path:
            full_route_path = path

    route_path_js = "[" + ",".join([f"[{p[0]},{p[1]}]" for p in full_route_path]) + "]"

    replacements_js_items = []
    for r in dispatch_results:
        if r["type"] != "bus" or not r.get("replacement_bus_id"):
            continue
        bus_lat = float(r["bus_lat"])
        bus_lon = float(r["bus_lon"])
        dest_lat = r.get("destination_lat") or prob_lat
        dest_lon = r.get("destination_lon") or prob_lon

        if full_route_path:
            bus_idx = find_closest_idx_py(full_route_path, bus_lat, bus_lon)
            prob_idx = find_closest_idx_py(full_route_path, prob_lat, prob_lon)
            dest_idx = find_closest_idx_py(full_route_path, dest_lat, dest_lon)
            seg1 = full_route_path[bus_idx:prob_idx + 1] if bus_idx <= prob_idx else full_route_path[prob_idx:bus_idx + 1][::-1]
            seg2 = full_route_path[prob_idx:dest_idx + 1] if prob_idx <= dest_idx else full_route_path[dest_idx:prob_idx + 1][::-1]
        else:
            api_key = st.secrets.get("TOMTOM_API_KEY", "")
            if api_key:
                seg1 = get_tomtom_route(bus_lat, bus_lon, prob_lat, prob_lon, api_key)
                seg2 = get_tomtom_route(prob_lat, prob_lon, dest_lat, dest_lon, api_key)
            else:
                seg1 = [[bus_lat, bus_lon], [prob_lat, prob_lon]]
                seg2 = [[prob_lat, prob_lon], [dest_lat, dest_lon]]

        seg1_js = "[" + ",".join([f"[{p[0]},{p[1]}]" for p in seg1]) + "]"
        seg2_js = "[" + ",".join([f"[{p[0]},{p[1]}]" for p in seg2]) + "]"
        dest_name = r["destination_stop"].replace("'", "\\'").replace('"', '\\"')
        bus_id_safe = r["replacement_bus_id"].replace("'", "\\'").replace('"', '\\"')
        replacements_js_items.append(
            f'{{id:"{bus_id_safe}",dest:"{dest_name}",absorb:{r["passengers_to_absorb"]},seg1:{seg1_js},seg2:{seg2_js}}}'
        )

    replacements_json = "[" + ",".join(replacements_js_items) + "]"

    stop_js = "null"
    if stop_lat and stop_lon and stop_name:
        safe_name = stop_name.replace("'", "\\'").replace('"', '\\"')
        stop_js = f'{{name:"{safe_name}",lat:{stop_lat},lon:{stop_lon}}}'

    html = f"""
    <!DOCTYPE html><html><head>
      <meta charset="utf-8"/>
      <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
      <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
      <style>
        *{{margin:0;padding:0;}} body{{font-family:'Segoe UI',sans-serif;}}
        #map{{height:460px;width:100%;}}
        #bar{{padding:8px 14px;background:#f8f9fa;border-top:1px solid #e5e7eb;display:flex;gap:10px;align-items:center;flex-wrap:wrap;}}
        .btn{{padding:5px 13px;border-radius:6px;border:none;cursor:pointer;font-size:12px;font-weight:600;background:#16a34a;color:#fff;}}
        #legend{{display:flex;gap:12px;font-size:11px;flex-wrap:wrap;}}
        .leg-item{{display:flex;align-items:center;gap:4px;}}
        .leg-dot{{width:10px;height:10px;border-radius:50%;}}
      </style>
    </head><body>
      <div id="map"></div>
      <div id="bar">
        <span id="status" style="font-size:13px;color:#d97706;font-weight:600;">🚌 Phase 1: Heading to breakdown...</span>
        <button class="btn" onclick="replay()">↺ Replay</button>
        <div id="legend">
          <div class="leg-item"><div class="leg-dot" style="background:#ef4444"></div>Breakdown</div>
          <div class="leg-item"><div class="leg-dot" style="background:#7c3aed"></div>Checkpoint</div>
          <div class="leg-item"><div class="leg-dot" style="background:#f97316"></div>Bus (en route)</div>
          <div class="leg-item"><div class="leg-dot" style="background:#22c55e"></div>Bus (carrying pax)</div>
          <div class="leg-item"><div class="leg-dot" style="background:#0ea5e9"></div>Destination</div>
        </div>
      </div>
      <script>
        const map=L.map('map').setView([{prob_lat},{prob_lon}],14);
        L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png',{{maxZoom:19}}).addTo(map);
        // TomTom traffic flow layer
        if("{tomtom_key}") {{
            L.tileLayer(
               'https://api.tomtom.com/traffic/map/4/tile/flow/absolute/{{z}}/{{x}}/{{y}}.png?key={tomtom_key}',
                {{maxZoom:19, opacity:0.7}}
            ).addTo(map);
        }}
        if({route_path_js}.length>0)L.polyline({route_path_js},{{color:'#fb923c',weight:2.5,opacity:0.45}}).addTo(map);

        const probIcon=L.divIcon({{html:'<div style="width:22px;height:22px;background:#ef4444;border:3px solid #fff;border-radius:50%;box-shadow:0 0 0 6px rgba(239,68,68,0.25)"></div>',iconSize:[22,22],iconAnchor:[11,11]}});
        L.marker([{prob_lat},{prob_lon}],{{icon:probIcon,zIndexOffset:1000}}).bindPopup('<b>🚨 {problem_bus_id}</b><br>BREAKDOWN').addTo(map).openPopup();

        const stopData={stop_js};
        if(stopData){{
          const si=L.divIcon({{html:'<div style="width:14px;height:14px;background:#7c3aed;border:2px solid #fff;border-radius:50%;"></div>',iconSize:[14,14],iconAnchor:[7,7]}});
          L.marker([stopData.lat,stopData.lon],{{icon:si,zIndexOffset:900}}).bindPopup('<b>🚏 Checkpoint</b><br>'+stopData.name).addTo(map);
        }}

        function makeIcon(c){{return L.divIcon({{html:'<div style="width:16px;height:16px;background:'+c+';border:2px solid #fff;border-radius:50%;"></div>',iconSize:[16,16],iconAnchor:[8,8]}});}}

        const replacements={replacements_json};
        replacements.forEach(r=>{{
          const lastPt=r.seg2[r.seg2.length-1]||[{prob_lat},{prob_lon}];
          const di=L.divIcon({{html:'<div style="width:12px;height:12px;background:#0ea5e9;border:2px solid #fff;border-radius:50%;"></div>',iconSize:[12,12],iconAnchor:[6,6]}});
          L.marker(lastPt,{{icon:di,zIndexOffset:800}}).bindTooltip('🏁 '+r.dest,{{permanent:false}}).addTo(map);
        }});

        const markers=replacements.map(r=>{{
          const m=L.marker(r.seg1[0]||[{prob_lat},{prob_lon}],{{icon:makeIcon('#f97316'),zIndexOffset:500}})
            .bindTooltip(r.id+' → '+r.dest,{{permanent:true,direction:'right',offset:[10,0]}}).addTo(map);
          if(r.seg1.length>1)L.polyline(r.seg1,{{color:'#ea580c',weight:3,opacity:0.7,dashArray:'6 4'}}).addTo(map);
          if(r.seg2.length>1)L.polyline(r.seg2,{{color:'#16a34a',weight:3,opacity:0.7,dashArray:'6 4'}}).addTo(map);
          return {{marker:m,marker_id:r.id,seg1:r.seg1,seg2:r.seg2,dest:r.dest,absorb:r.absorb}};
        }});

        function pointOnPath(seg,t){{
          if(!seg||!seg.length)return[0,0];
          if(seg.length===1)return seg[0];
          let len=0,lens=[];
          for(let i=1;i<seg.length;i++){{let d=Math.sqrt((seg[i][0]-seg[i-1][0])**2+(seg[i][1]-seg[i-1][1])**2);lens.push(d);len+=d;}}
          if(!len)return seg[0];
          let target=t*len,walked=0;
          for(let i=0;i<lens.length;i++){{
            if(walked+lens[i]>=target)return[seg[i][0]+(target-walked)/lens[i]*(seg[i+1][0]-seg[i][0]),seg[i][1]+(target-walked)/lens[i]*(seg[i+1][1]-seg[i][1])];
            walked+=lens[i];
          }}
          return seg[seg.length-1];
        }}

        function ease(t){{return t<0.5?2*t*t:-1+(4-2*t)*t;}}
        let start=null,phase=1;
        function anim(ts){{
          if(!start)start=ts;
          const raw=Math.min((ts-start)/30000,1);
          if(raw<0.4){{
            if(phase!==1){{phase=1;document.getElementById('status').textContent='🚌 Phase 1: Replacement buses heading to breakdown...';markers.forEach(m=>m.marker.setIcon(makeIcon('#f97316')));}}
            markers.forEach(m=>m.marker.setLatLng(pointOnPath(m.seg1,ease(raw/0.4))));
          }}else{{
            if(phase!==2){{
              phase=2;
              document.getElementById('status').textContent='✅ Passengers aboard! Buses heading to destinations...';
              markers.forEach(m=>{{m.marker.setIcon(makeIcon('#22c55e'));m.marker.bindPopup('<b>'+m.marker_id+'</b><br>✅ '+m.absorb+' pax aboard<br>→ '+m.dest).openPopup();}});
            }}
            markers.forEach(m=>m.marker.setLatLng(pointOnPath(m.seg2,ease((raw-0.4)/0.6))));
          }}
          if(raw<1)requestAnimationFrame(anim);
          else document.getElementById('status').textContent='🏁 All buses reached their destinations!';
        }}
        function replay(){{start=null;phase=0;
          document.getElementById('status').textContent='🚌 Phase 1: Replacement buses heading to breakdown...';
          markers.forEach(m=>{{m.marker.setLatLng(m.seg1[0]||[{prob_lat},{prob_lon}]);m.marker.setIcon(makeIcon('#f97316'));m.marker.closePopup();}});
          requestAnimationFrame(anim);
        }}
        requestAnimationFrame(anim);
      </script></body></html>
    """
    components.html(html, height=530)


def render_destination_input_ui(bus_id, df, stops, stop_times, trips):
    """Render UI for entering passenger destinations."""
    bus_row = df[df["bus_id"] == bus_id]
    if bus_row.empty:
        return None

    total_pax = int(bus_row["passengers"].iloc[0])
    problem_route = str(bus_row["route_id"].iloc[0]) if "route_id" in bus_row.columns else None
    lat = float(bus_row["lat"].iloc[0])
    lon = float(bus_row["lon"].iloc[0])

    st.markdown(f"""
    <div style="background:#fff7ed;border:1px solid #fed7aa;border-radius:10px;padding:16px 20px;margin-bottom:16px;">
      <div style="font-size:14px;font-weight:700;color:#c2410c;margin-bottom:4px;">🚨 Bus {bus_id} broke down</div>
      <div style="font-size:13px;color:#7c2d12;">Route: <b>{problem_route}</b> &nbsp;|&nbsp; Total passengers: <b>{total_pax}</b></div>
      <div style="font-size:12px;color:#92400e;margin-top:6px;">Only buses whose routes actually serve the destination will be assigned. Stranded passengers will require manual intervention.</div>
    </div>
    """, unsafe_allow_html=True)

    init_key = f"auto_dest_{bus_id}"
    if init_key not in st.session_state:
        ahead_stops = get_stops_along_route(problem_route, lat, lon)
        if ahead_stops and len(ahead_stops) > 0:
            num_stops = min(random.randint(1, 3), len(ahead_stops))
            chosen_stops = random.sample(ahead_stops, num_stops)
        else:
            # KL fallback stops
            dummy_stops = [
                {"stop_name": "KL Sentral", "stop_lat": 3.1341, "stop_lon": 101.6865},
                {"stop_name": "Masjid Jamek", "stop_lat": 3.1490, "stop_lon": 101.6963},
                {"stop_name": "Chow Kit", "stop_lat": 3.1636, "stop_lon": 101.7014},
                {"stop_name": "Titiwangsa", "stop_lat": 3.1758, "stop_lon": 101.7057},
                {"stop_name": "KLCC", "stop_lat": 3.1579, "stop_lon": 101.7123},
                {"stop_name": "Dang Wangi", "stop_lat": 3.1567, "stop_lon": 101.7034},
                {"stop_name": "Pudu", "stop_lat": 3.1415, "stop_lon": 101.7090},
            ]
            num_stops = random.randint(1, 3)
            chosen_stops = random.sample(dummy_stops, num_stops)

        splits = []
        remaining_pax = total_pax
        for i, stop in enumerate(chosen_stops):
            if i == len(chosen_stops) - 1:
                pax_for_stop = remaining_pax
            else:
                max_pax = remaining_pax - (len(chosen_stops) - 1 - i)
                pax_for_stop = random.randint(1, max(1, max_pax))
            splits.append({
                "stop_name": stop["stop_name"],
                "passengers": pax_for_stop,
                "stop_lat": stop.get("stop_lat"),
                "stop_lon": stop.get("stop_lon")
            })
            remaining_pax -= pax_for_stop
            if remaining_pax <= 0:
                break
        st.session_state[init_key] = splits

    splits = st.session_state[init_key]
    st.write("**Assumed Passenger Destinations:**")
    df_splits = pd.DataFrame(splits)[["stop_name", "passengers"]]
    df_splits.columns = ["Destination Stop", "Passengers"]
    st.dataframe(df_splits, use_container_width=True)

    if st.button(f"🚀 Dispatch Replacement Buses", key=f"dest_submit_{bus_id}", type="primary"):
        return splits
    return None


def show_debug_panel(df, shapes, trips):
    """Show debug information about route matching."""
    with st.expander("🔧 Debug: Route ID Check", expanded=False):
        st.write("**Realtime route_ids:**")
        st.write(sorted(df["route_id"].dropna().unique().tolist()))
        if not trips.empty:
            rt_routes = set(df["route_id"].dropna().astype(str).unique())
            static_routes = set(trips["route_id"].dropna().astype(str).unique())
            overlap = rt_routes & static_routes
            st.success(f"✅ {len(overlap)} matching routes") if overlap else st.error("❌ NO OVERLAP")
        route_counts = df.groupby("route_id")["bus_id"].count().reset_index()
        route_counts.columns = ["route_id", "bus_count"]
        st.dataframe(route_counts.sort_values("bus_count", ascending=False), use_container_width=True)


def render_live_bus_map(display_df):
    """Render the live bus map showing all active vehicles."""
    pending_ids = set(st.session_state.pending_replacements.keys())
    override_ids = set(st.session_state.replacement_overrides.keys())
    buses_json = []
    for _, row in display_df.iterrows():
        bid = str(row["bus_id"])
        color = "#ef4444" if bid in pending_ids else "#f97316" if bid in override_ids else "#22c55e"
        status = "BREAKDOWN" if bid in pending_ids else "Replacement" if bid in override_ids else "Active"
        buses_json.append(f'{{id:"{bid}",lat:{row["lat"]},lon:{row["lon"]},pax:{row["passengers"]},color:"{color}",status:"{status}"}}')
    center_lat, center_lon = display_df["lat"].mean(), display_df["lon"].mean()
    map_html = f"""
    <!DOCTYPE html><html><head><meta charset="utf-8"/>
    <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
    <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
    <style>*{{margin:0;padding:0;}}#map{{height:500px;}}</style>
    </head><body><div id="map"></div><script>
    const map=L.map('map').setView([{center_lat},{center_lon}],12);
    L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png',{{maxZoom:19}}).addTo(map);
    [{",".join(buses_json)}].forEach(b=>{{
      const m=b.status==='BREAKDOWN'
        ?L.marker([b.lat,b.lon],{{icon:L.divIcon({{html:'<div style="width:18px;height:18px;background:'+b.color+';border:3px solid #fff;border-radius:50%;"></div>',iconSize:[18,18]}})}})
        :L.circleMarker([b.lat,b.lon],{{radius:b.status==='Replacement'?8:6,fillColor:b.color,color:'#fff',weight:1.5,fillOpacity:0.9}});
      m.bindTooltip('<b>'+b.id+'</b><br>'+b.pax+' pax<br>'+b.status).addTo(map);
    }});
    </script></body></html>
    """
    components.html(map_html, height=540)


# ----------------------------
# MAIN APP
# ----------------------------
def main():
    """Main Streamlit application."""
    st.set_page_config(layout="wide")
    st.title("Real-Time Bus Monitoring System (Rapid Bus KL)")

    # Initialize session state
    for key, default in {
        "replaced_buses": {},
        "pending_replacements": {},
        "confirmed_replacements": set(),
        "replacement_overrides": {},
        "passenger_data": {},
        "destination_inputs": {},
        "destination_confirmed": set(),
    }.items():
        if key not in st.session_state:
            st.session_state[key] = default

    # Load data
    with st.spinner("⏳ Loading GTFS data (first load ~30s, then cached for 24h)..."):
        shapes, trips, stops, stop_times = load_gtfs_static()

    merged_stop_times = preprocess_merged_stop_times(stop_times, stops)

    # Initialize LLM
    llm = initialize_llm()

    # Fetch and process vehicle data
    df = fetch_realtime_data()
    if not df.empty:
        df = add_synthetic_passenger_data(df)
        df = apply_overrides(df)
        display_df = df[~df["bus_id"].isin(st.session_state.confirmed_replacements)].copy()
    else:
        display_df = pd.DataFrame()

    # Sidebar controls
    st.sidebar.header("⚙ Controls")
    auto_refresh = st.sidebar.checkbox("Auto Refresh (30 sec)", value=False)

    if st.sidebar.button("🔄 Reset All"):
        for key in ["replaced_buses", "pending_replacements", "replacement_overrides",
                    "passenger_data", "destination_inputs", "destination_confirmed"]:
            if isinstance(st.session_state.get(key), set):
                st.session_state[key] = set()
            else:
                st.session_state[key] = {}
        st.session_state.confirmed_replacements = set()
        for k in list(st.session_state.keys()):
            if k.startswith("dest_") or k.startswith("auto_dest_"):
                del st.session_state[k]
        st.rerun()

    st.sidebar.write("---")
    st.sidebar.write("### 🚨 Problem Bus")
    selected_problem = ""

    if not display_df.empty:
        all_bus_ids = sorted(display_df["bus_id"].tolist())
        selected_problem = st.sidebar.selectbox(
            "Search & Select Problem Bus ID:",
            options=[""] + all_bus_ids,
            format_func=lambda x: "— Select a bus —" if x == "" else (
                f"🚨 {x}  |  {display_df[display_df['bus_id']==x]['passengers'].iloc[0]} pax  |  "
                f"{display_df[display_df['bus_id']==x]['occupancy'].iloc[0]}  |  "
                f"Route: {display_df[display_df['bus_id']==x]['route_id'].iloc[0]}"
            ),
            key="problem_bus_select"
        )
        if selected_problem:
            bus_info = display_df[display_df["bus_id"] == selected_problem].iloc[0]
            st.sidebar.error(
                f"**Bus ID:** {selected_problem}\n\n"
                f"**Route:** {bus_info.get('route_id', 'N/A')}\n\n"
                f"**Passengers:** {bus_info['passengers']}\n\n"
                f"**Occupancy:** {bus_info['occupancy']}"
            )
            result = find_currentNext(bus_info['lat'], bus_info['lon'], bus_info.get('route_id', ''))
            st.sidebar.write(f"Result test from created API:")
            st.sidebar.json(result)

    else:
        st.sidebar.warning("No bus data available.")

    st.sidebar.write("---")
    

    # Main content
    if display_df.empty:
        st.warning("No live vehicle data available.")
    else:
        show_debug_panel(df, shapes, trips)
        st.subheader(f"🚌 Active Vehicles: {len(display_df)}")
        st.write("### Passenger Summary")
        for level, emoji in {"Very High": "🔴", "High": "🟠", "Moderate": "🟡", "Low": "🟢"}.items():
            buses = display_df[display_df["occupancy"] == level]
            if len(buses) > 0:
                with st.expander(f"{emoji} {level} — {len(buses)} buses"):
                    show_df = buses[["bus_id", "route_id", "passengers"]].copy()
                    show_df.columns = ["Bus ID", "Route", "Passengers"]
                    st.dataframe(show_df.sort_values("Passengers", ascending=False).reset_index(drop=True))

        # Step 1: Passenger Destinations
        if (selected_problem
            and selected_problem not in st.session_state.pending_replacements
            and selected_problem not in st.session_state.confirmed_replacements
            and selected_problem not in st.session_state.destination_confirmed):
            st.write("---")
            st.write("### 📍 Step 1: Passenger Destinations")
            remaining_stops = find_currentNext(
                bus_info['lat'],
                bus_info['lon'],
                bus_info['route_id']
            )

            total_pax = int(bus_info["passengers"])

            destination_splits = generate_destination_splits_auto(
                remaining_stops,
                total_pax
            )

            st.session_state.destination_inputs[selected_problem] = destination_splits
            st.session_state.destination_confirmed.add(selected_problem)

            # if destination_splits:
            #     st.session_state.destination_inputs[selected_problem] = destination_splits
            #     st.session_state.destination_confirmed.add(selected_problem)
            #     st.rerun()

        # Step 2: Find Replacements & Analyze
        if (selected_problem
            and selected_problem in st.session_state.destination_confirmed
            and selected_problem not in st.session_state.pending_replacements
            and selected_problem not in st.session_state.confirmed_replacements):

            dest_splits = st.session_state.destination_inputs.get(selected_problem, [])
            if not dest_splits:
                total_pax = int(df[df["bus_id"] == selected_problem]["passengers"].iloc[0])
                dest_splits = [{"stop_name": "Next Stop", "passengers": total_pax, "stop_lat": None, "stop_lon": None}]

            with st.spinner(f"🔍 Finding replacement buses for {selected_problem}..."):
                dispatch_results = find_replacement_buses_by_destination(
                    selected_problem, df, dest_splits, shapes, trips, stops, stop_times, radius=5.0
                )

            stop_name, stop_lat, stop_lon = get_nearest_stop(
                float(df[df["bus_id"] == selected_problem]["lat"].iloc[0]),
                float(df[df["bus_id"] == selected_problem]["lon"].iloc[0]),
                str(df[df["bus_id"] == selected_problem]["route_id"].iloc[0]),
                trips, stops, stop_times
            )

            if dispatch_results:
                with st.spinner("🤖 AI analyzing..."):
                    problem_route = str(df[df["bus_id"] == selected_problem]["route_id"].iloc[0])
                    analysis, backup_suggestions = analyze_and_backup_combined(
                        selected_problem, df, dispatch_results, stop_name, problem_route, llm
                    )
                st.session_state.pending_replacements[selected_problem] = {
                    "dispatch_results": dispatch_results,
                    "analysis": analysis,
                    "backup_suggestions": backup_suggestions,
                    "breakdown_passengers": int(df[df["bus_id"] == selected_problem]["passengers"].iloc[0]),
                    "stop_name": stop_name,
                    "stop_lat": stop_lat,
                    "stop_lon": stop_lon,
                }
                st.rerun()
            else:
                st.error(f"❌ No replacement found for {selected_problem}.")
                if st.button("↩ Re-enter destinations", key="redo_dest"):
                    st.session_state.destination_confirmed.discard(selected_problem)
                    st.rerun()

        # Step 3: Display pending replacements with confirmation
        if st.session_state.pending_replacements:
            st.write("---")
            st.write("### 🔁 Pending Replacements")

            for bus_id, info in list(st.session_state.pending_replacements.items()):
                dispatch_results = info["dispatch_results"]
                problem_route_series = df[df["bus_id"] == bus_id]["route_id"]
                problem_route = problem_route_series.iloc[0] if not problem_route_series.empty else "N/A"

                st.error(f"🚨 Problem Bus: **{bus_id}** (Route **{problem_route}**) — {info['breakdown_passengers']} passengers")
                if info["analysis"]:
                    st.info(f"🤖 **AI Analysis:** {info['analysis']}")

                st.write("**Dispatch Plan:**")
                plan_rows = []
                for r in dispatch_results:
                    if r["type"] == "bus" and r.get("replacement_bus_id"):
                        plan_rows.append({
                            "Type": "🚌 Bus",
                            "Destination": r["destination_stop"],
                            "Passengers": r["passengers_to_absorb"],
                            "Replacement": r["replacement_bus_id"],
                            "Route": r.get("replacement_route", "—"),
                            "Same Route": "✅" if r.get("same_route") else "⚠️ Diff (serves dest)",
                            "ETA Pickup": f"{r.get('traffic_to_pickup','⚪')} {r.get('eta_to_pickup_min','?')} min",
                            "ETA Dest": f"{r.get('traffic_to_dest','⚪')} {r.get('eta_to_dest_min','?')} min",
                        })
                    elif r["type"] == "stranded":
                        plan_rows.append({
                            "Type": "❌ Stranded",
                            "Destination": r["destination_stop"],
                            "Passengers": f"⚠️ {r['stranded']} need help",
                            "Replacement": "None",
                            "Route": "—",
                            "Same Route": "—",
                            "ETA Pickup": "—",
                            "ETA Dest": "—",
                        })
                st.dataframe(pd.DataFrame(plan_rows), use_container_width=True)

                st.write("#### 🗺️ Live Dispatch & Solution")
                map_col, summary_col = st.columns([3, 1])
                with map_col:
                    render_leaflet_animated_map_destination(
                        df, bus_id, dispatch_results, shapes, trips,
                        info.get("stop_name"), info.get("stop_lat"), info.get("stop_lon")
                    )
                with summary_col:
                    render_solution_flowchart_destination(
                        bus_id, df, dispatch_results,
                        info.get("stop_name"), problem_route, info.get("backup_suggestions")
                    )

                col1, col2, col3 = st.columns(3)
                with col1:
                    if st.button(f"✅ Confirm for {bus_id}", key=f"confirm_{bus_id}"):
                        replaced_ids = [r["replacement_bus_id"] for r in dispatch_results if r.get("replacement_bus_id")]
                        st.session_state.replaced_buses[bus_id] = replaced_ids
                        st.session_state.confirmed_replacements.add(bus_id)
                        for r in dispatch_results:
                            if r["type"] == "bus" and r.get("replacement_bus_id"):
                                st.session_state.passenger_data[r["replacement_bus_id"]] = r["passengers_after"]
                                st.session_state.replacement_overrides[r["replacement_bus_id"]] = {
                                    "lat": r["bus_lat"], "lon": r["bus_lon"],
                                    "passengers": r["passengers_after"],
                                    "occupancy": get_occupancy_label(r["passengers_after"])
                                }
                        del st.session_state.pending_replacements[bus_id]
                        st.success(f"✅ Confirmed!")
                        st.rerun()
                with col2:
                    if st.button(f"↩ Edit Destinations", key=f"edit_{bus_id}"):
                        del st.session_state.pending_replacements[bus_id]
                        st.session_state.destination_confirmed.discard(bus_id)
                        if f"auto_dest_{bus_id}" in st.session_state:
                            del st.session_state[f"auto_dest_{bus_id}"]
                        st.rerun()
                with col3:
                    if st.button(f"❌ Cancel for {bus_id}", key=f"cancel_{bus_id}"):
                        del st.session_state.pending_replacements[bus_id]
                        st.session_state.destination_confirmed.discard(bus_id)
                        if f"auto_dest_{bus_id}" in st.session_state:
                            del st.session_state[f"auto_dest_{bus_id}"]
                        st.rerun()

        # Step 4: Replacement log
        if st.session_state.replaced_buses:
            st.write("---")
            st.write("### ✅ Replacement Log")
            log_rows = []
            for prob, repls in st.session_state.replaced_buses.items():
                dest_splits = st.session_state.destination_inputs.get(prob, [])
                for i, repl in enumerate(repls if isinstance(repls, list) else [repls]):
                    override = st.session_state.replacement_overrides.get(repl, {})
                    dest = dest_splits[i]["stop_name"] if i < len(dest_splits) else "—"
                    log_rows.append({
                        "Problem Bus": prob, "Replacement": repl, "Destination": dest,
                        "Final Passengers": override.get("passengers", "N/A"),
                        "Occupancy": override.get("occupancy", "N/A")
                    })
            st.dataframe(pd.DataFrame(log_rows), use_container_width=True)

        # Live bus map
        st.write("---")
        st.write("### 🗺️ Live Bus Map")
        render_live_bus_map(display_df)

    if auto_refresh:
        time.sleep(30)
        st.rerun()


if __name__ == "__main__":
    main()
