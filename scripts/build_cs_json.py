import json
import math
import os
from datetime import datetime, timezone
import numpy as np
import xarray as xr
from ecmwf.opendata import Client

FIX_COORDS = [
    {"name": "RJAA",  "lat": 35.7720, "lng": 140.3929},
    {"name": "REDEK", "lat": 35.4789, "lng": 139.8927},
    {"name": "ISAKY", "lat": 33.2062, "lng": 129.6530},
    {"name": "ONIKU", "lat": 32.1950, "lng": 126.6547},
    {"name": "LAMEN", "lat": 31.3910, "lng": 123.5540},
    {"name": "IPRAG", "lat": 31.1000, "lng": 122.9000},
    {"name": "HSN",   "lat": 30.8000, "lng": 122.4000},
    {"name": "OVNEV", "lat": 30.3000, "lng": 121.9000},
    {"name": "ZSNB",  "lat": 29.8267, "lng": 121.4619},
]

LEVEL_MAP = [
    (10,  975),
    (50,  850),
    (90,  700),
    (130, 600),
    (170, 500),
    (210, 400),
    (250, 300),
    (290, 250),
    (330, 200),
    (370, 175),
    (410, 150),
]

GRIB_FILE = "/tmp/ecmwf_wind_pl.grib2"
OUT_JSON  = "data/ecmwf_rjaa_zsnb.json"


def uv_to_dir_speed_kt(u_ms: float, v_ms: float):
    speed_kt = math.hypot(u_ms, v_ms) * 1.9438444924406048
    to_deg = math.degrees(math.atan2(u_ms, v_ms)) % 360.0
    from_deg = (to_deg + 180.0) % 360.0
    return round(from_deg) % 360, round(speed_kt, 1)


def angle_diff_0_180(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def fetch_ecmwf_grib():
    client = Client(source="ecmwf")
    client.retrieve(
        type="fc",
        step=0,
        stream="oper",
        levtype="pl",
        levelist=[1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150],
        param=["u", "v"],
        area=[42.0, 118.0, 26.0, 145.0],
        target=GRIB_FILE,
    )


def find_nearest_pressure(available_levels, target_hpa):
    return min(available_levels, key=lambda p: abs(float(p) - float(target_hpa)))


def build_cross_section_json():
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    ds = xr.open_dataset(GRIB_FILE, engine="cfgrib", backend_kwargs={"indexpath": ""})
    avail_pl = [int(v) for v in ds["isobaricInhPa"].values]
    lon_vals = ds["longitude"].values
    is_0_360 = float(np.nanmax(lon_vals)) > 180.0

    chart_data = []
    for fx in FIX_COORDS:
        lat = fx["lat"]
        query_lng = (fx["lng"] % 360.0) if (is_0_360 and fx["lng"] < 0) else fx["lng"]

        raw_pts = []
        for fl, target_hpa in LEVEL_MAP:
            pl_use = find_nearest_pressure(avail_pl, target_hpa)
            u_val = float(ds["u"].sel(isobaricInhPa=pl_use).interp(latitude=lat, longitude=query_lng, method="linear").values)
            v_val = float(ds["v"].sel(isobaricInhPa=pl_use).interp(latitude=lat, longitude=query_lng, method="linear").values)
            w_dir, w_spd = uv_to_dir_speed_kt(u_val, v_val)
            raw_pts.append({"fl": fl, "dir": w_dir, "speed": w_spd})

        levels_out = []
        for idx, pt in enumerate(raw_pts):
            if idx == 0:
                vws_per_1k = 0.0
                dir_shift_per_1k = 0.0
            else:
                prev = raw_pts[idx - 1]
                d_fl_1k = max((pt["fl"] - prev["fl"]) / 1000.0, 0.01)
                vws_per_1k = abs(pt["speed"] - prev["speed"]) / d_fl_1k
                dir_shift_per_1k = angle_diff_0_180(pt["dir"], prev["dir"]) / d_fl_1k

            levels_out.append({
                "fl": pt["fl"],
                "dir": pt["dir"],
                "speed": pt["speed"],
                "vws": round(vws_per_1k, 1),
                "dirShift": round(dir_shift_per_1k, 1),
            })

        chart_data.append({
            "fix": fx["name"],
            "levels": levels_out,
        })

    out_obj = {
        "updatedUtc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "ECMWF Open Data (IFS)",
        "license": "CC-BY-4.0",
        "attribution": "© European Centre for Medium-Range Weather Forecasts (ECMWF). Source: www.ecmwf.int. Licensed under CC-BY-4.0.",
        "routeLabel": "RJAA-ZSNB",
        "fixList": [x["name"] for x in FIX_COORDS],
        "chartData": chart_data,
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, ensure_ascii=False, indent=2)

    print("Saved:", OUT_JSON)


if __name__ == "__main__":
    fetch_ecmwf_grib()
    build_cross_section_json()
