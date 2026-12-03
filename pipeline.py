"""ADS-B მონაცემთა დამუშავების პაიპლაინი (საბაკალავრო პროექტის მეთოდოლოგია, თავი 3).

ეტაპები: ჩატვირთვა -> გაწმენდა -> ფრენებად სეგმენტაცია (20 წთ) -> დინამიკური
მახასიათებლები (haversine) -> ფრენის ფაზები -> Isolation Forest.
"""
import csv
import io

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

GAP_MINUTES = 20          # ფრენის სეგმენტის გამყოფი დროითი ზღვარი
CLIMB_FPM = 300           # +300 ფუტ/წთ -> Climb, -300 -> Descent
FEATURES = ["altitude_ft", "ground_speed_kt", "vertical_rate_fpm"]
R_KM = 6371.0088


def load_csv(source) -> pd.DataFrame:
    """csv.reader-ით კითხულობს ფაილს (ზოგ სვეტში მრავალელემენტიანი ველებია)
    და ტოვებს მხოლოდ საჭირო სვეტებს: time, icao, latitude, longitude, altitude."""
    if hasattr(source, "read"):
        raw = source.read()
        text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw
        reader = csv.reader(io.StringIO(text))
    else:
        reader = csv.reader(open(source, encoding="utf-8", errors="replace", newline=""))
    header = [h.strip().lower() for h in next(reader)]
    header = ["longitude" if h == "longtitude" else h for h in header]  # დაწერის შეცდომის გასწორება

    def idx(*names):
        for n in names:
            if n in header:
                return header.index(n)
        return None

    i_ts, i_unix = idx("timestamp"), idx("timestamp_unix")
    i_icao, i_lat, i_lon, i_alt = idx("icao"), idx("latitude"), idx("longitude"), idx("altitude")
    if None in (i_icao, i_lat, i_lon, i_alt) or (i_ts is None and i_unix is None):
        raise ValueError("CSV-ში საჭიროა სვეტები: timestamp/timestamp_unix, icao, latitude, longitude, altitude")
    need = max(x for x in (i_ts, i_unix, i_icao, i_lat, i_lon, i_alt) if x is not None)
    rows = []
    for r in reader:
        if len(r) > need:
            rows.append((r[i_unix] if i_unix is not None else None,
                         r[i_ts] if i_ts is not None else None,
                         r[i_icao], r[i_lat], r[i_lon], r[i_alt]))
    df = pd.DataFrame(rows, columns=["unix", "ts", "icao", "latitude", "longitude", "altitude_ft"])
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    t = pd.to_datetime(pd.to_numeric(df["unix"], errors="coerce"), unit="s", utc=True)
    if t.isna().all() and df["ts"].notna().any():
        t = pd.to_datetime(df["ts"], errors="coerce", utc=True)
    df["time"] = t
    for c in ("latitude", "longitude", "altitude_ft"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["icao"] = df["icao"].astype(str).str.strip().str.upper()
    df = df.dropna(subset=["time", "latitude", "longitude", "altitude_ft", "icao"])
    df = df[df["latitude"].between(-90, 90) & df["longitude"].between(-180, 180)]
    return df[["time", "icao", "latitude", "longitude", "altitude_ft"]].sort_values(["icao", "time"]).reset_index(drop=True)


def segment_flights(df: pd.DataFrame, gap_minutes: float = GAP_MINUTES) -> pd.DataFrame:
    df = df.copy()
    gap = df.groupby("icao")["time"].diff().dt.total_seconds() / 60
    new = gap.isna() | (gap > gap_minutes)
    df["flight_id"] = new.groupby(df["icao"]).cumsum().astype(int)
    return df


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * R_KM * np.arcsin(np.sqrt(a))


def bearing_deg(lat1, lon1, lat2, lon2):
    p1, p2, dl = np.radians(lat1), np.radians(lat2), np.radians(lon2 - lon1)
    y = np.sin(dl) * np.cos(p2)
    x = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    return (np.degrees(np.arctan2(y, x)) + 360) % 360


def add_dynamics(df: pd.DataFrame) -> pd.DataFrame:
    """წინა წერტილი განისაზღვრება მხოლოდ ერთი icao + flight_id-ის ფარგლებში."""
    df = df.copy()
    g = df.groupby(["icao", "flight_id"])
    prev = {c: g[c].shift(1) for c in ("latitude", "longitude", "altitude_ft")}
    dt_s = g["time"].diff().dt.total_seconds()
    dt_s = dt_s.where(dt_s > 0)
    df["dt_s"] = dt_s
    df["dist_km"] = haversine_km(prev["latitude"], prev["longitude"], df["latitude"], df["longitude"])
    df["ground_speed_kt"] = df["dist_km"] / 1.852 / (dt_s / 3600)
    df["track_deg"] = bearing_deg(prev["latitude"], prev["longitude"], df["latitude"], df["longitude"])
    df["vertical_rate_fpm"] = (df["altitude_ft"] - prev["altitude_ft"]) / (dt_s / 60)
    v = df["vertical_rate_fpm"]
    df["phase"] = np.select([v.isna(), v > CLIMB_FPM, v < -CLIMB_FPM], ["Unknown", "Climb", "Descent"], "Level/Cruise")
    return df


def detect_anomalies(df: pd.DataFrame, contamination: float = 0.05) -> pd.DataFrame:
    """Isolation Forest მხოლოდ იმ წერტილებზე, სადაც სამივე ნიშანი გამოთვლილია."""
    df = df.copy()
    df["evaluable"] = df[FEATURES].notna().all(axis=1) & np.isfinite(df[FEATURES]).all(axis=1)
    df["anomaly"] = False
    ev = df[df["evaluable"]]
    if len(ev) >= 10:
        X = RobustScaler().fit_transform(ev[FEATURES])
        model = IsolationForest(n_estimators=300, contamination=contamination, random_state=42)
        df.loc[ev.index, "anomaly"] = model.fit_predict(X) == -1
    return df


def run_pipeline(df_raw: pd.DataFrame, gap_minutes: float = GAP_MINUTES, contamination: float = 0.05) -> pd.DataFrame:
    return detect_anomalies(add_dynamics(segment_flights(clean(df_raw), gap_minutes)), contamination)


def summary(df: pd.DataFrame) -> dict:
    return {
        "records": len(df),
        "icao": df["icao"].nunique(),
        "flights": df.groupby(["icao", "flight_id"]).ngroups,
        "evaluable": int(df["evaluable"].sum()),
        "not_evaluable": int((~df["evaluable"]).sum()),
        "anomalies": int(df["anomaly"].sum()),
    }


def demo_data(seed: int = 7) -> pd.DataFrame:
    """სინთეზური სადემონსტრაციო მონაცემები (არა რეალური ADS-B) — მხოლოდ საიტის გასატესტად."""
    rng = np.random.default_rng(seed)
    rows, t0 = [], 1_686_380_000
    for k in range(60):
        icao = f"DEMO{k:02d}"
        lat, lon, alt = 44.5 + rng.normal(0, .6), 11.5 + rng.normal(0, .8), rng.uniform(5000, 36000)
        brg, vr = rng.uniform(0, 360), rng.normal(0, 800)
        t = t0 + int(rng.integers(0, 40_000))
        for _ in range(int(rng.integers(6, 40))):
            t += int(rng.integers(20, 150))
            spd = rng.uniform(180, 450) / 3600 * 1.852
            d = spd * (t - (t - 60)) / 111.0
            lat += d * np.cos(np.radians(brg)); lon += d * np.sin(np.radians(brg)) / np.cos(np.radians(lat))
            alt = max(0, alt + vr * 1.0 + rng.normal(0, 200))
            if rng.random() < .03: alt += rng.choice([-9000, 9000])  # ხელოვნური გადახრა
            rows.append((t, None, icao, lat, lon, alt))
    return pd.DataFrame(rows, columns=["unix", "ts", "icao", "latitude", "longitude", "altitude_ft"])
