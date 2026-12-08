"""
Topic 22 : Night-Time Policing in Indian Cities
            Deployment, Vulnerability and Service-Delivery Gaps
File      : t22_generate_data.py
Purpose   : Build a realistic synthetic, multi-source dataset for the study.

Why synthetic?  Station-level night-shift rosters and call-level Dial-112
(ERSS) logs are not released publicly in India. So the three sources below are
simulated, but the parameters are anchored to published figures where they
exist (BPR&D Data on Police Organisations: actual police-population ratio of
roughly 150-160 per lakh, women ~9-10% of the force).

Three sources with deliberately different schemas (to practise integration):
  1. stations_master.csv        - structured, one row per police station
  2. erss_night_calls_2025.json - semi-structured, nested call records
  3. ngo_safety_audit.csv       - a citizen safety audit run by an NGO, with
                                  different station names, city spellings
                                  and units (population in lakh, not thousand)

Data-quality problems are injected on purpose (missing values, unit errors,
impossible response times, duplicate calls, sentinel codes) so that the
cleaning steps in t22_analysis.py have real work to do.

Run:  python t22_generate_data.py
"""
import os
import json
import numpy as np
import pandas as pd

ROLL_NO = 12413003                      # University Roll Number = seed
np.random.seed(ROLL_NO)

BASE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(BASE, "data", "raw")
os.makedirs(RAW, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Station master
# ---------------------------------------------------------------------------
CITIES = {                 # city : (code, n_stations, lat, lon)
    "Delhi":     ("DEL", 20, 28.61, 77.21),
    "Mumbai":    ("MUM", 18, 19.08, 72.88),
    "Bengaluru": ("BLR", 17, 12.97, 77.59),
    "Kolkata":   ("KOL", 15, 22.57, 88.36),
    "Chennai":   ("CHE", 15, 13.08, 80.27),
    "Hyderabad": ("HYD", 15, 17.39, 78.49),
    "Pune":      ("PUN", 13, 18.52, 73.86),
    "Ahmedabad": ("AMD", 13, 23.02, 72.57),
    "Jaipur":    ("JAI", 12, 26.91, 75.79),
    "Lucknow":   ("LKO", 12, 26.85, 80.95),
}
PREFIX = ["Shanti", "Nehru", "Gandhi", "Ashok", "Rajiv", "Indira", "Model",
          "Civil", "Patel", "Tilak", "Subhash", "Kamla", "Laxmi", "Ram",
          "Krishna", "Vikas", "Azad", "Sarojini", "Lajpat", "Bhagat"]
SUFFIX = ["Nagar", "Vihar", "Colony", "Puram", "Ganj", "Bagh", "Market",
          "Enclave", "Chowk", "Road"]
AREA_TYPES = ["Commercial", "Residential", "Industrial", "Mixed-use", "Peri-urban"]
AREA_P = [0.18, 0.32, 0.12, 0.23, 0.15]
ZONES = ["North", "South", "East", "West", "Central"]

rows = []
for city, (code, n, lat0, lon0) in CITIES.items():
    used = set()
    for k in range(1, n + 1):
        while True:
            name = f"{np.random.choice(PREFIX)} {np.random.choice(SUFFIX)}"
            if name not in used:
                used.add(name)
                break
        atype = np.random.choice(AREA_TYPES, p=AREA_P)
        # jurisdiction area (km2): peri-urban stations cover much larger ground
        area = {"Commercial": 4, "Residential": 7, "Industrial": 11,
                "Mixed-use": 8, "Peri-urban": 26}[atype] * np.random.lognormal(0, 0.35)
        density = {"Commercial": 14, "Residential": 24, "Industrial": 6,
                   "Mixed-use": 18, "Peri-urban": 3.5}[atype] * np.random.lognormal(0, 0.3)
        resident_k = round(area * density, 1)                  # thousands
        # night population: CBDs empty out, residential fills up
        night_factor = {"Commercial": 0.55, "Residential": 1.08, "Industrial": 0.70,
                        "Mixed-use": 0.92, "Peri-urban": 1.02}[atype]
        night_k = round(resident_k * night_factor * np.random.normal(1, 0.04), 1)
        nightlife = np.clip({"Commercial": 7, "Residential": 3, "Industrial": 2,
                             "Mixed-use": 6, "Peri-urban": 1.5}[atype]
                            + np.random.normal(0, 1.4), 0, 10)
        slum_pct = np.clip(np.random.beta(2, 7) * 100
                           + (12 if atype in ("Industrial", "Peri-urban") else 0), 0, 85)
        streetlight = np.clip({"Commercial": 86, "Residential": 74, "Industrial": 58,
                               "Mixed-use": 72, "Peri-urban": 47}[atype]
                              + np.random.normal(0, 9) - 0.15 * slum_pct, 15, 100)
        # sanctioned strength roughly proportional to population, with noise
        sanctioned = int(resident_k * np.random.normal(1.75, 0.25) + 40)
        vacancy = np.clip(np.random.normal(0.21, 0.07), 0.03, 0.45)
        actual = int(sanctioned * (1 - vacancy))
        night_share = np.clip(np.random.normal(0.24, 0.045), 0.13, 0.36)
        night_officers = max(6, int(actual * night_share))
        women_night = int(np.random.binomial(night_officers, 0.085))
        pcr = max(1, int(round(area / 6 + np.random.poisson(1.5))))
        cctv = int(np.random.poisson(area * (55 if atype == "Commercial" else 22)))
        pink = np.random.rand() < (0.55 if atype in ("Commercial", "Mixed-use") else 0.25)
        rows.append(dict(
            station_id=f"PS-{code}-{k:03d}", station_name=f"{name} Police Station",
            city=city, zone=np.random.choice(ZONES), area_type=atype,
            area_km2=round(area, 2), resident_pop_k=resident_k, night_pop_k=night_k,
            nightlife_index=round(nightlife, 1), slum_pct=round(slum_pct, 1),
            streetlight_coverage_pct=round(streetlight, 1),
            sanctioned_strength=sanctioned, actual_strength=actual,
            night_shift_officers=night_officers, women_officers_night=women_night,
            night_pcr_vehicles=pcr, cctv_cameras=cctv,
            pink_patrol="Yes" if pink else "No",
            lat=round(lat0 + np.random.normal(0, 0.08), 5),
            lon=round(lon0 + np.random.normal(0, 0.08), 5)))

stations = pd.DataFrame(rows)

# --- inject realistic data-quality problems into the master ----------------
n = len(stations)
# (a) missing values: MAR -- peri-urban stations report CCTV/streetlight less often
p_miss = np.where(stations.area_type == "Peri-urban", 0.22, 0.06)
stations.loc[np.random.rand(n) < p_miss, "cctv_cameras"] = np.nan
stations.loc[np.random.rand(n) < p_miss, "streetlight_coverage_pct"] = np.nan
stations.loc[np.random.rand(n) < 0.06, "women_officers_night"] = np.nan
stations.loc[np.random.rand(n) < 0.05, "night_pcr_vehicles"] = np.nan
# (b) unit errors: three stations typed area in hectares instead of km2
bad = np.random.choice(n, 3, replace=False)
stations.loc[bad, "area_km2"] = stations.loc[bad, "area_km2"] * 100
# (c) one impossible coverage value
stations.loc[np.random.choice(n), "streetlight_coverage_pct"] = 112.0
stations.to_csv(os.path.join(RAW, "stations_master.csv"), index=False)
print(f"stations_master.csv        : {stations.shape}")

# ---------------------------------------------------------------------------
# 2. ERSS (Dial-112) call log -- 24 hours, so night can be compared with day
# ---------------------------------------------------------------------------
CATS = ["Crime against women", "Theft/Snatching", "Assault/Brawl",
        "Road accident", "Domestic dispute", "Public nuisance",
        "Burglary", "Missing person/Other"]
# hourly weight profile for each category (index 0 = 00:00-00:59)
def profile(peak_hours, base=1.0, peak=3.0):
    w = np.full(24, base)
    for h in peak_hours:
        w[h] = peak
    return w / w.sum()

HOUR_P = {
    "Crime against women":  profile([19, 20, 21, 22, 23, 0], 1, 2.6),
    "Theft/Snatching":      profile([18, 19, 20, 21, 22], 1, 2.2),
    "Assault/Brawl":        profile([21, 22, 23, 0, 1, 2], 0.8, 3.4),
    "Road accident":        profile([22, 23, 0, 1, 2, 3], 1, 2.4),
    "Domestic dispute":     profile([20, 21, 22, 23], 1, 2.5),
    "Public nuisance":      profile([22, 23, 0, 1], 0.7, 3.0),
    "Burglary":             profile([1, 2, 3, 4], 0.6, 4.0),
    "Missing person/Other": profile(list(range(9, 19)), 1, 1.6),
}
CAT_MIX = np.array([0.13, 0.19, 0.15, 0.12, 0.13, 0.11, 0.07, 0.10])
NIGHT = set([22, 23, 0, 1, 2, 3, 4, 5])          # 22:00 - 05:59

calls = []
cid = 0
for s in stations.itertuples():
    area_true = s.area_km2 / 100 if s.area_km2 > 150 else s.area_km2
    light = s.streetlight_coverage_pct if not np.isnan(s.streetlight_coverage_pct) else 60
    # yearly volume ~ population, nightlife, slum share
    lam = (s.resident_pop_k * 1.15 + 18 * s.nightlife_index + 1.6 * s.slum_pct) * 1.05
    n_calls = np.random.poisson(lam)
    # categories: darker / more slum-heavy areas see more crimes against women
    mix = CAT_MIX.copy()
    mix[0] *= 1 + (70 - light) / 120 + s.slum_pct / 160
    mix[2] *= 1 + s.nightlife_index / 12
    mix = mix / mix.sum()
    cats = np.random.choice(CATS, size=n_calls, p=mix)
    pcr = s.night_pcr_vehicles if not np.isnan(s.night_pcr_vehicles) else 2
    for c in cats:
        cid += 1
        hour = np.random.choice(24, p=HOUR_P[c])
        month = np.random.randint(1, 13)
        day = np.random.randint(1, 29)
        minute = np.random.randint(0, 60)
        is_night = hour in NIGHT
        # response model (minutes): distance proxy + vehicle stretch + traffic
        reach = np.sqrt(area_true / max(pcr, 1)) * 2.2
        traffic = {"Commercial": 5.5, "Mixed-use": 4, "Residential": 3,
                   "Industrial": 2, "Peri-urban": 1.5}[s.area_type]
        if is_night:
            stretch = 1.0 + 0.9 * (6.0 / max(s.night_shift_officers, 6)) ** 0.5
            mu = 4.0 + reach * stretch + 0.4 * traffic - 0.03 * (light - 60)
        else:
            mu = 4.0 + reach + traffic
        if c == "Crime against women" and s.pink_patrol == "Yes":
            mu -= 1.5
        arrival = max(2.0, np.random.lognormal(np.log(max(mu, 3)), 0.38))
        dispatch = max(0.3, np.random.gamma(2.0, 0.9 + (0.6 if is_night else 0)))
        rec = {
            "call_id": f"ERSS25{cid:07d}",
            "ps_code": s.station_id,
            "ts": f"2025-{month:02d}-{day:02d}T{hour:02d}:{minute:02d}:00+05:30",
            "event": {"category": c,
                      "priority": "P1" if c in ("Crime against women", "Assault/Brawl",
                                                 "Road accident") else "P2"},
            "caller": {"gender": "F" if np.random.rand() < (0.78 if c == "Crime against women"
                                                             else 0.31) else "M",
                       "age_band": np.random.choice(["<18", "18-30", "31-45", "46-60", "60+"],
                                                    p=[0.05, 0.38, 0.32, 0.17, 0.08])},
            "response": {"dispatch_min": round(dispatch, 1),
                         "arrival_min": round(arrival, 1),
                         "status": "closed"},
        }
        calls.append(rec)

# --- inject call-log veracity problems -------------------------------------
N = len(calls)
idx = np.random.permutation(N)
for i in idx[: int(0.045 * N)]:                    # unattended / not logged
    calls[i]["response"]["arrival_min"] = None
    calls[i]["response"]["status"] = np.random.choice(["no_unit", "cancelled"])
for i in idx[int(0.045 * N): int(0.050 * N)]:      # sentinel code 999
    calls[i]["response"]["arrival_min"] = 999
for i in idx[int(0.050 * N): int(0.054 * N)]:      # arrival before dispatch
    r = calls[i]["response"]
    r["arrival_min"] = round(max(0.1, r["dispatch_min"] - 1.0), 1)
for i in idx[int(0.054 * N): int(0.056 * N)]:      # negative (clock error)
    calls[i]["response"]["arrival_min"] = -round(np.random.uniform(1, 20), 1)
for i in idx[int(0.056 * N): int(0.062 * N)]:      # caller gender not recorded
    calls[i]["caller"]["gender"] = None
dups = [json.loads(json.dumps(calls[i])) for i in idx[int(0.062 * N): int(0.072 * N)]]
calls.extend(dups)                                 # ~1 % duplicate uploads

with open(os.path.join(RAW, "erss_night_calls_2025.json"), "w") as f:
    json.dump({"source": "Synthetic ERSS-112 extract", "year": 2025,
               "timezone": "Asia/Kolkata", "records": calls}, f)
print(f"erss_night_calls_2025.json : {len(calls):,} call records")

# ---------------------------------------------------------------------------
# 3. NGO safety audit (different schema, names and units)
# ---------------------------------------------------------------------------
CITY_ALIAS = {"Delhi": "New Delhi", "Mumbai": "Bombay", "Bengaluru": "Bangalore",
              "Kolkata": "Calcutta", "Chennai": "Madras"}
aud = []
for s in stations.sample(frac=0.88, random_state=ROLL_NO % 1000).itertuples():
    base = s.station_name.replace(" Police Station", "")
    style = np.random.randint(4)
    name = [f"P.S. {base}", f"{base.upper()} PS", f"{base} Thana", f"PS {base.lower()}"][style]
    city = CITY_ALIAS.get(s.city, s.city) if np.random.rand() < 0.6 else s.city.upper()
    light_true = s.streetlight_coverage_pct if not np.isnan(s.streetlight_coverage_pct) else 55
    unsafe = np.clip(25 + 0.45 * (70 - light_true) + 0.35 * s.slum_pct
                     + 2.0 * s.nightlife_index + np.random.normal(0, 6), 3, 95)
    women_unsafe = np.clip(unsafe + np.random.normal(14, 5), 5, 98)
    aud.append({
        "PoliceStation": name, "City": city,
        "respondents": int(np.random.randint(40, 160)),
        "felt_unsafe_after_10pm_pct": round(unsafe, 1),
        "women_felt_unsafe_pct": round(women_unsafe, 1),
        # NGO counts working lights on a sample walk -> conflicts with master
        "streetlights_working_pct": round(np.clip(light_true + np.random.normal(-6, 7), 5, 100), 1),
        "population_lakh": round(s.resident_pop_k / 100 * np.random.normal(1.03, 0.03), 2),
        "patrol_seen_last_week_pct": round(np.clip(18 + 3.2 * s.night_shift_officers
                                                   / max(s.area_km2 if s.area_km2 < 150 else s.area_km2 / 100, 1)
                                                   + np.random.normal(0, 7), 2, 95), 1),
        "audit_month": np.random.choice(["2025-02", "2025-06", "2025-10"]),
    })
audit = pd.DataFrame(aud)
# a few stations audited twice (re-visit) -> entity duplicates with conflicts
rep = audit.sample(6, random_state=7).copy()
rep["audit_month"] = "2025-11"
rep["felt_unsafe_after_10pm_pct"] = (rep["felt_unsafe_after_10pm_pct"]
                                     + np.random.normal(0, 4, len(rep))).round(1)
audit = pd.concat([audit, rep], ignore_index=True)
audit.to_csv(os.path.join(RAW, "ngo_safety_audit.csv"), index=False)
print(f"ngo_safety_audit.csv       : {audit.shape}")
