import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import pipeline as P

st.set_page_config(page_title="ADS-B ანომალიების გამოვლენა", page_icon="✈️", layout="wide")
ASSETS = os.path.join(os.path.dirname(__file__), "assets")
REPO_CSV = os.path.join(os.path.dirname(__file__), "data", "adsb_hexagon_data.csv")
MAP_STYLE = "carto-darkmatter"


def fig_img(name, caption):
    st.image(os.path.join(ASSETS, name), caption=caption, use_container_width=True)


@st.cache_data(show_spinner="მონაცემები მუშავდება…")
def process(kind, payload, gap, cont):
    if kind == "upload":
        import io
        raw = P.load_csv(io.BytesIO(payload))
    elif kind == "repo":
        raw = P.load_csv(REPO_CSV)
    else:
        raw = P.demo_data()
    return P.run_pipeline(raw, gap, cont)


def map_view(df):
    lat, lon = df["latitude"], df["longitude"]
    span = max(lat.max() - lat.min(), (lon.max() - lon.min()) * np.cos(np.radians(lat.mean())), 0.01)
    zoom = float(np.clip(np.log2(360 / span) - 1.2, 1, 12))
    return dict(style=MAP_STYLE, center=dict(lat=float(lat.mean()), lon=float(lon.mean())), zoom=zoom)


def scatter_map(df, title):
    n, a = df[~df["anomaly"]], df[df["anomaly"]]
    fig = go.Figure()
    fig.add_trace(go.Scattermap(lat=n["latitude"], lon=n["longitude"], mode="markers",
                                marker=dict(size=4, color="#2ecc71"), name="ნორმალური / შეუფასებელი",
                                text=n["icao"], hoverinfo="text"))
    fig.add_trace(go.Scattermap(lat=a["latitude"], lon=a["longitude"], mode="markers",
                                marker=dict(size=7, color="#ff3b6b"), name="ანომალიის კანდიდატი",
                                text=a["icao"] + " · " + a["altitude_ft"].round().astype(int).astype(str) + " ft",
                                hoverinfo="text"))
    fig.update_layout(title=title, map=map_view(df), height=620, margin=dict(l=0, r=0, t=40, b=0),
                      legend=dict(orientation="h", y=0.02))
    return fig


def flight_map(f):
    fig = go.Figure(go.Scattermap(lat=f["latitude"], lon=f["longitude"], mode="lines", line=dict(width=3, color="#3498db"), name="ტრაექტორია"))
    n, a = f[~f["anomaly"]], f[f["anomaly"]]
    fig.add_trace(go.Scattermap(lat=n["latitude"], lon=n["longitude"], mode="markers", marker=dict(size=9, color="#2ecc71"), name="ნორმალური"))
    fig.add_trace(go.Scattermap(lat=a["latitude"], lon=a["longitude"], mode="markers", marker=dict(size=13, color="#ff3b6b"), name="ანომალიის კანდიდატი"))
    fig.update_layout(map=map_view(f), height=480, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h"))
    return fig


def flight_3d(f):
    fig = go.Figure(go.Scatter3d(x=f["longitude"], y=f["latitude"], z=f["altitude_ft"], mode="lines", line=dict(width=5, color="#3498db"), name="ტრაექტორია"))
    n, a = f[~f["anomaly"]], f[f["anomaly"]]
    fig.add_trace(go.Scatter3d(x=n["longitude"], y=n["latitude"], z=n["altitude_ft"], mode="markers", marker=dict(size=4, color="#2ecc71"), name="ნორმალური"))
    fig.add_trace(go.Scatter3d(x=a["longitude"], y=a["latitude"], z=a["altitude_ft"], mode="markers", marker=dict(size=7, color="#ff3b6b", symbol="diamond"), name="ანომალია"))
    fig.update_layout(height=480, margin=dict(l=0, r=0, t=10, b=0),
                      scene=dict(xaxis_title="Longitude", yaxis_title="Latitude", zaxis_title="Altitude (ft)"))
    return fig


def profiles(f):
    fig = make_subplots(rows=2, cols=2, subplot_titles=("სიმაღლე (ft)", "მიწისპირა სიჩქარე (kt)", "კურსი (°)", "ვერტიკალური სიჩქარე (ft/min)"))
    for (r, c), col, color in [((1, 1), "altitude_ft", "#6c7bff"), ((1, 2), "ground_speed_kt", "#ff6b4a"),
                               ((2, 1), "track_deg", "#1abc9c"), ((2, 2), "vertical_rate_fpm", "#a55eea")]:
        fig.add_trace(go.Scatter(x=f["time"], y=f[col], mode="lines+markers", line=dict(color=color), showlegend=False), row=r, col=c)
    fig.update_layout(height=520, margin=dict(l=10, r=10, t=40, b=10))
    return fig


def phases_fig(f):
    colors = {"Climb": "#2ecc71", "Level/Cruise": "#f1c40f", "Descent": "#e74c3c", "Unknown": "#95a5a6"}
    fig = go.Figure(go.Scatter(x=f["time"], y=f["altitude_ft"], mode="lines", line=dict(color="#7f8c8d"), name="სიმაღლე"))
    for ph, col in colors.items():
        s = f[f["phase"] == ph]
        if len(s):
            fig.add_trace(go.Scatter(x=s["time"], y=s["altitude_ft"], mode="markers", marker=dict(size=10, color=col), name=ph))
    fig.update_layout(height=380, yaxis_title="Altitude (ft)", margin=dict(l=10, r=10, t=10, b=10))
    return fig


# ---------------------------------------------------------------- sidebar
st.sidebar.title("✈️ ADS-B ანალიზი")
options = ["CSV-ის ატვირთვა", "სადემონსტრაციო მონაცემები (სინთეზური)"]
if os.path.exists(REPO_CSV):
    options.insert(0, "data/adsb_hexagon_data.csv")
src = st.sidebar.radio("მონაცემთა წყარო", options)
gap = st.sidebar.slider("ფრენის გამყოფი ზღვარი (წუთი)", 5, 60, P.GAP_MINUTES)
cont = st.sidebar.slider("contamination (Isolation Forest)", 0.01, 0.20, 0.05, 0.01)
st.sidebar.caption("ნაშრომში: ზღვარი = 20 წთ, contamination = 0.05, n_estimators = 300, random_state = 42.")

data = None
if src.startswith("data/"):
    data = process("repo", None, gap, cont)
elif src.startswith("CSV"):
    up = st.sidebar.file_uploader("ატვირთე adsb_hexagon_data.csv", type=["csv"])
    if up is not None:
        try:
            data = process("upload", up.getvalue(), gap, cont)
        except Exception as e:  # noqa: BLE001
            st.sidebar.error(f"ფაილის წაკითხვა ვერ მოხერხდა: {e}")
else:
    data = process("demo", None, gap, cont)
    st.sidebar.warning("ნაჩვენებია სინთეზური მონაცემები და არა რეალური ADS-B ჩანაწერები.")

# ---------------------------------------------------------------- header
st.title("საჰაერო ხომალდების ფრენის ტრაექტორიებში ანომალიების გამოვლენა მანქანური სწავლების მეთოდებით")
st.caption("საბაკალავრო პროექტი · ლუკა გვირჯიშვილი · ხელმძღვანელი: სოფიო ბარნოვი · საქართველოს საავიაციო უნივერსიტეტი · 2025")

tabs = st.tabs(["მიმოხილვა", "მეთოდოლოგია", "მონაცემები და შედეგები", "ფრენის ანალიზი", "გლობალური რუკა", "ნაშრომის ნახაზები", "დასკვნა"])

with tabs[0]:
    st.subheader("კვლევის მიზანი")
    st.write("ADS-B მონაცემებზე დაფუძნებული პროგრამული პროტოტიპის შემუშავება, რომელიც აღადგენს ფრენის ტრაექტორიებს, "
             "ითვლის დინამიკურ მახასიათებლებს, Isolation Forest-ით ავლენს სტატისტიკურად უჩვეულო დაკვირვებებს და ვიზუალიზებს შედეგებს.")
    c = st.columns(4)
    for col, (v, l) in zip(c, [("39,820", "ADS-B ჩანაწერი"), ("4,481", "უნიკალური ICAO"), ("11,809", "ფრენის სეგმენტი"), ("1,401 / 28,006", "მონიშნული / შეფასებადი")]):
        col.metric(l, v)
    st.caption("ზემოთ — ნაშრომში მიღებული შედეგები (adsb_hexagon_data.csv).")
    st.subheader("საკვლევი კითხვები")
    st.markdown("- **RQ1.** რამდენად შესაძლებელია ADS-B მონაცემებიდან ტრაექტორიებისა და დინამიკური მახასიათებლების აღდგენა?\n"
                "- **RQ2.** როგორ გამოიყენება Isolation Forest სტატისტიკურად უჩვეულო დაკვირვებების გამოსავლენად და რა შეზღუდვები აქვს?\n"
                "- **RQ3.** როგორ უწყობს ხელს ვიზუალიზაცია ტრაექტორიებისა და ანომალიების ინტერპრეტაციას?")
    st.info("გამოვლენილი წერტილები არის შემდგომი შესწავლის კანდიდატები და არა დადასტურებული საავიაციო ინციდენტები.")

with tabs[1]:
    fig_img("fig1_workflow.png", "ნახ. 1. ADS-B მონაცემთა დამუშავებისა და ანომალიების გამოვლენის სამუშაო პროცესი")
    st.markdown("""
1. **ჩატვირთვა და გაწმენდა** — `csv.reader`, საჭირო სვეტები, დროისა და რიცხვითი ტიპების გარდაქმნა, დალაგება `icao` + დროით.
2. **ფრენებად სეგმენტაცია** — ერთი ICAO-ს მიმდევრულ ჩანაწერებს შორის დროითი შუალედი >20 წთ ნიშნავს ახალ ფრენას.
3. **დინამიკური მახასიათებლები** — haversine მანძილი, მიწისპირა სიჩქარე (kt), კურსი, ვერტიკალური სიჩქარე (ft/min); მხოლოდ ერთი `icao`+`flight_id`-ის ფარგლებში.
4. **ფრენის ფაზები** — >+300 ft/min: Climb · <−300 ft/min: Descent · სხვა: Level/Cruise · პირველი წერტილი: Unknown.
5. **Isolation Forest** — ნიშნები: სიმაღლე, მიწისპირა სიჩქარე, ვერტიკალური სიჩქარე; `RobustScaler`, `n_estimators=300`, `contamination=0.05`, `random_state=42`.
6. **ვიზუალიზაცია** — 2D/3D რუკები და დროითი პროფილები (Plotly).
""")
    st.warning("სიჩქარეები ორ მიმდევრულ დაკვირვებას შორის საშუალო მნიშვნელობებია და არა მყისიერი ინსტრუმენტული გაზომვა. 20-წუთიანი ზღვარი პროექტის პრაქტიკული არჩევანია.")

with tabs[2]:
    st.subheader("ნაშრომში მიღებული შედეგები")
    st.table(pd.DataFrame({"მაჩვენებელი": ["სრული ჩანაწერები", "უნიკალური ICAO", "ფრენის სეგმენტები", "შეფასებადი წერტილები", "შეუფასებელი წერტილები"],
                           "შედეგი": ["39,820", "4,481", "11,809", "28,006", "11,814"]}))
    st.table(pd.DataFrame({"ექსპერიმენტი": ["ერთი ფრენის დემონსტრაცია (4D226D)", "გლობალური ანალიზი"],
                           "მონაცემები": ["8 წერტილი", "28,006 შეფასებადი წერტილი"],
                           "პარამეტრი": ["contamination=0.20", "contamination=0.05"],
                           "შედეგი": ["2 მონიშნული კანდიდატი", "1,401 მონიშნული კანდიდატი"]}))
    st.subheader("მიმდინარე გაშვების შედეგები (არჩეული წყარო და პარამეტრები)")
    if data is None:
        st.info("აირჩიე მონაცემთა წყარო მარცხენა პანელში.")
    else:
        s = P.summary(data)
        c = st.columns(5)
        for col, (l, k) in zip(c, [("ჩანაწერები", "records"), ("უნიკალური ICAO", "icao"), ("ფრენის სეგმენტები", "flights"),
                                  ("შეფასებადი", "evaluable"), ("მონიშნული კანდიდატები", "anomalies")]):
            col.metric(l, f"{s[k]:,}")
        st.caption(f"შეუფასებელი წერტილები: {s['not_evaluable']:,} (პირველი წერტილები ფრენაში — დინამიკა ვერ გამოითვლება; ისინი ავტომატურად ნორმალურად არ ითვლება).")
        pc = data["phase"].value_counts().reset_index()
        pc.columns = ["ფაზა", "წერტილები"]
        st.plotly_chart(go.Figure(go.Bar(x=pc["ფაზა"], y=pc["წერტილები"], marker_color="#4F8BF9")).update_layout(height=300, margin=dict(t=10)), use_container_width=True)

with tabs[3]:
    if data is None:
        st.info("აირჩიე მონაცემთა წყარო მარცხენა პანელში.")
    else:
        counts = data.groupby("icao").size().sort_values(ascending=False)
        default = "4D226D" if "4D226D" in counts.index else counts.index[0]
        c1, c2 = st.columns(2)
        icao = c1.selectbox("საჰაერო ხომალდი (ICAO)", list(counts.index), index=list(counts.index).index(default),
                            format_func=lambda x: f"{x} ({counts[x]} ჩანაწერი)")
        fl = data[data["icao"] == icao]
        fids = fl.groupby("flight_id").size()
        fid = c2.selectbox("ფრენის სეგმენტი", list(fids.index),
                           format_func=lambda i: f"#{i} · {fl[fl.flight_id == i]['time'].min():%Y-%m-%d %H:%M} · {fids[i]} წერტილი")
        f = fl[fl["flight_id"] == fid].sort_values("time")
        dur = (f["time"].max() - f["time"].min()).total_seconds() / 60
        m = st.columns(4)
        m[0].metric("წერტილები", len(f))
        m[1].metric("ხანგრძლივობა", f"{dur:.2f} წთ")
        m[2].metric("სიმაღლე", f"{f['altitude_ft'].iloc[0]:,.0f} → {f['altitude_ft'].iloc[-1]:,.0f} ft")
        m[3].metric("ჯამური მანძილი", f"{f['dist_km'].sum():.2f} კმ")
        a, b = st.columns(2)
        a.markdown("**2D რუკა**"); a.plotly_chart(flight_map(f), use_container_width=True)
        b.markdown("**3D ტრაექტორია**"); b.plotly_chart(flight_3d(f), use_container_width=True)
        st.markdown("**დინამიკური პროფილები**"); st.plotly_chart(profiles(f), use_container_width=True)
        st.markdown("**ფრენის ფაზები**"); st.plotly_chart(phases_fig(f), use_container_width=True)
        with st.expander("მონაცემთა ცხრილი"):
            st.dataframe(f.drop(columns=["evaluable"]), use_container_width=True)
        if len(f) < 10:
            st.caption("ფრენა მცირე რაოდენობის წერტილებით არის წარმოდგენილი — Isolation Forest გლობალურ მოდელზეა გაშვებული და ამ სეგმენტზე ცალკე არ ფასდება.")

with tabs[4]:
    if data is None:
        st.info("აირჩიე მონაცემთა წყარო მარცხენა პანელში.")
    else:
        mx = 30000
        view = data if len(data) <= mx else pd.concat([data[data["anomaly"]], data[~data["anomaly"]].sample(max(mx - int(data["anomaly"].sum()), 1000), random_state=1)])
        st.plotly_chart(scatter_map(view, f"მონაცემთა გეოგრაფიული განაწილება (მონიშნული: {int(data['anomaly'].sum()):,})"), use_container_width=True)
        top = data[data["anomaly"]].sort_values("altitude_ft", ascending=False).head(50)
        with st.expander("მონიშნული წერტილები (ზედა 50 სიმაღლით)"):
            st.dataframe(top[["time", "icao", "flight_id", "latitude", "longitude", "altitude_ft", "ground_speed_kt", "vertical_rate_fpm", "phase"]], use_container_width=True)

with tabs[5]:
    figs = [("fig1_workflow.png", "ნახ. 1. სამუშაო პროცესი"), ("fig2_global_map.png", "ნახ. 2. მონაცემთა სრული ნაკრების გეოგრაფიული განაწილება და უჩვეულო დაკვირვებები"),
            ("fig3_map_8points.png", "ნახ. 3. 4D226D — 2023 წლის 10 ივნისის ფრენის რვა წერტილი რუკაზე"), ("fig4_3d_trajectory.png", "ნახ. 4. ფრენის სივრცული გადაადგილება 3D ხედში"),
            ("fig5_dynamics.png", "ნახ. 5. სიმაღლე, სიჩქარე, კურსი და ვერტიკალური სიჩქარე დროის ფუნქციად"), ("fig6_phases.png", "ნახ. 6. არჩეული სეგმენტის ფაზები"),
            ("fig7_anomaly_2d.png", "ნახ. 7. ორი სტატისტიკურად უჩვეულო კანდიდატი რვაწერტილიან სეგმენტში"), ("fig8_anomaly_3d.png", "ნახ. 8. ანომალიის კანდიდატების 3D ვიზუალიზაცია"),
            ("fig9_dashboard.png", "ნახ. 9. ტრაექტორიის, დინამიკისა და ანომალიების ერთობლივი წარმოდგენა")]
    cols = st.columns(2)
    for i, (n, cap) in enumerate(figs):
        with cols[i % 2]:
            fig_img(n, cap)

with tabs[6]:
    st.markdown("""
**შედეგების შეჯამება.** 39,820 ჩანაწერიდან გამოიყო 11,809 ფრენის სეგმენტი; 28,006 შეფასებად წერტილზე Isolation Forest-მა (contamination = 0.05) 1,401 წერტილი მონიშნა.
ჰიპოთეზა H1 პრაქტიკულად დადასტურდა; H2 მხარდაჭერილია როგორც უჩვეულო დაკვირვებების გამოვლენის შესაძლებლობა, მაგრამ არა როგორც რეალური ინციდენტების ამოცნობის სიზუსტე.

**შეზღუდვები:** მონაცემთა არათანაბარი სიმჭიდროვე · გამოთვლილი სიჩქარეების საშუალო ხასიათი · 20-წუთიანი ზღვრის პრაქტიკული არჩევანი · ეტიკეტირებული ანომალიების არარსებობა (Precision/Recall/F1 ვერ გამოითვლება).

**რეკომენდაციები:** უფრო უწყვეტი მონაცემები · სიჩქარის დამოუკიდებელი გადამოწმება · ეტიკეტირებული მონაცემებით ვალიდაცია · შედარება LOF-თან და One-Class SVM-თან · შეფასებადი/შეუფასებელი/კანდიდატი წერტილების მკაფიო გამიჯვნა.
""")
    st.error("სისტემა არის სასწავლო-კვლევითი პროტოტიპი და არ არის განკუთვნილი ფრენის უსაფრთხოების ოპერატიული გადაწყვეტილებებისთვის.")
