
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent

DATA_FILE = ROOT / "data" / "processed" / "clustered_planets.csv"
METRICS_FILE = ROOT / "artifacts" / "model_metrics.json"


# --------------------------------------------------
# 2. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="NASA Exoplanet Explorer",
    page_icon="🪐",
    layout="wide"
)


# --------------------------------------------------
# 3. CUSTOM WEBSITE DESIGN
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #080b20, #111936, #211344);
    color: white;
}

h1, h2, h3 {
    color: #ffffff !important;
}

p, label, .stMarkdown {
    color: #dce5ff;
}

[data-testid="stMetric"] {
    background: linear-gradient(135deg, #18264d, #30205c);
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #5366bd;
    box-shadow: 0 4px 15px rgba(0,0,0,0.3);
}

[data-testid="stMetricValue"] {
    color: #55e6ff;
}

[data-testid="stMetricLabel"] {
    color: #dce5ff;
}

section[data-testid="stSidebar"] {
    background: #10172f;
}

div.stButton > button {
    background: linear-gradient(90deg, #5146e5, #00bcd4);
    color: white;
    border-radius: 10px;
    border: none;
}

hr {
    border-color: #5264a8;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 4. LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_data():
    if not DATA_FILE.exists():
        return None

    return pd.read_csv(DATA_FILE)


@st.cache_data
def load_metrics():
    if not METRICS_FILE.exists():
        return {}

    with open(METRICS_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


df = load_data()
metrics = load_metrics()


# --------------------------------------------------
# 5. CHECK DATA
# --------------------------------------------------

if df is None:
    st.error("Dataset not found. Please run python model.py first.")
    st.stop()

if "cluster" not in df.columns:
    st.error("Cluster column not found. Please train the model again.")
    st.stop()

df["cluster"] = pd.to_numeric(df["cluster"], errors="coerce")
df = df.dropna(subset=["cluster"]).copy()
df["cluster"] = df["cluster"].astype(int)

# Convert numerical columns safely.
for column in ["pl_rade", "pl_orbper", "st_teff", "pl_eqt", "insol_used"]:
    if column in df.columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")


# --------------------------------------------------
# 6. HEADER
# --------------------------------------------------

st.markdown(
    "<h1 style='text-align:center; color:#55e6ff;'>🪐 NASA EXOPLANET EXPLORER</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align:center; font-size:18px;'>"
    "Explore confirmed exoplanets using NASA data and Machine Learning"
    "</p>",
    unsafe_allow_html=True
)

st.divider()


# --------------------------------------------------
# 7. MODEL PERFORMANCE
# --------------------------------------------------

st.subheader("🚀 Machine Learning Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Planets Analyzed", f"{len(df):,}")

with col2:
    st.metric("ML Algorithm", metrics.get("algorithm", "K-Means"))

with col3:
    st.metric("Clusters Created", metrics.get("clusters", df["cluster"].nunique()))

with col4:
    silhouette = metrics.get("silhouette_score")
    st.metric(
        "Silhouette Score",
        f"{silhouette:.4f}" if silhouette is not None else "N/A"
    )

st.caption(
    "The K-Means model groups planets by similarities in their measured "
    "astronomical characteristics. It does not predict life or habitability."
)

st.divider()


# --------------------------------------------------
# 8. SIDEBAR FILTERS
# --------------------------------------------------

st.sidebar.title("🔭 Explore Planets")

search = st.sidebar.text_input(
    "Search planet or host star"
)

available_clusters = sorted(df["cluster"].unique())

selected_clusters = st.sidebar.multiselect(
    "Select planet clusters",
    options=available_clusters,
    default=available_clusters,
    format_func=lambda x: f"Cluster {x}"
)

filtered = df[df["cluster"].isin(selected_clusters)].copy()

if search:
    search_columns = [
        column for column in ["pl_name", "hostname"]
        if column in filtered.columns
    ]

    if search_columns:
        mask = pd.Series(False, index=filtered.index)

        for column in search_columns:
            mask |= filtered[column].astype(str).str.contains(
                search, case=False, na=False
            )

        filtered = filtered[mask]


# Radius filter
if "pl_rade" in df.columns and df["pl_rade"].notna().any():
    min_radius = float(df["pl_rade"].min())
    max_radius = float(df["pl_rade"].max())

    if min_radius < max_radius:
        radius_range = st.sidebar.slider(
            "Planet Radius (Earth radii)",
            min_value=min_radius,
            max_value=max_radius,
            value=(min_radius, max_radius)
        )

        filtered = filtered[
            filtered["pl_rade"].between(
                radius_range[0], radius_range[1]
            )
        ]


st.sidebar.markdown("---")
st.sidebar.write("Choose clusters and filters to explore the dataset.")


# --------------------------------------------------
# 9. FILTERED DATA SUMMARY
# --------------------------------------------------

st.subheader("📊 Planet Dataset")

col1, col2 = st.columns(2)

with col1:
    st.metric("Matching Planets", f"{len(filtered):,}")

with col2:
    st.metric(
        "Clusters Selected",
        filtered["cluster"].nunique() if not filtered.empty else 0
    )

if filtered.empty:
    st.warning("No planets match your selected filters.")
    st.stop()


# --------------------------------------------------
# 10. CLUSTER DISTRIBUTION
# --------------------------------------------------


# --------------------------------------------------
# 10. CLUSTER DISTRIBUTION
# --------------------------------------------------

st.subheader("🌌 Machine Learning Cluster Distribution")

cluster_counts = (
    filtered["cluster"]
    .value_counts()
    .sort_index()
    .rename_axis("Cluster")
    .reset_index(name="Number of Planets")
)

cluster_counts["Cluster"] = (
    "Cluster " + cluster_counts["Cluster"].astype(str)
)

fig_cluster = px.bar(
    cluster_counts,
    x="Cluster",
    y="Number of Planets",
    color="Cluster",
    color_discrete_sequence=[
        "#00E5FF",
        "#A855F7",
        "#FFB703",
        "#FF4D8D"
    ],
    title="Number of Planets in Each Cluster",
    template="plotly_dark",
    text="Number of Planets"
)

fig_cluster.update_traces(
    textposition="outside",
    marker_line_width=0
)

fig_cluster.update_layout(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="white", size=14),
    title_font=dict(color="#55E6FF", size=20),
    xaxis=dict(title_font_color="white", tickfont_color="white"),
    yaxis=dict(title_font_color="white", tickfont_color="white"),
    showlegend=False
)

st.plotly_chart(fig_cluster, use_container_width=True)

# --------------------------------------------------
# 11. PLANET COMPARISON
# --------------------------------------------------


# --------------------------------------------------
# 11. PLANET COMPARISON
# --------------------------------------------------

st.subheader("🛰️ Planet Characteristics")

axis_labels = {
    "pl_rade": "Planet Radius (Earth radii)",
    "pl_orbper": "Orbital Period (days)",
    "st_teff": "Stellar Temperature (K)",
    "pl_eqt": "Equilibrium Temperature (K)",
    "insol_used": "Stellar Flux (Earth flux)"
}

x_options = [
    column for column in axis_labels
    if column in filtered.columns
    and filtered[column].notna().any()
]

if len(x_options) >= 2:

    x_axis = st.selectbox(
        "Select X-axis",
        x_options,
        format_func=lambda x: axis_labels[x],
        index=0
    )

    y_axis = st.selectbox(
        "Select Y-axis",
        x_options,
        format_func=lambda x: axis_labels[x],
        index=1
    )

    plot_data = filtered.dropna(
        subset=[x_axis, y_axis, "cluster"]
    ).copy()

    # Logarithmic axes require positive values.
    plot_data = plot_data[
        (plot_data[x_axis] > 0) &
        (plot_data[y_axis] > 0)
    ]

    plot_data["Cluster"] = (
        "Cluster " + plot_data["cluster"].astype(str)
    )

    if not plot_data.empty:

        colors = {
            "Cluster 0": "#00E5FF",
            "Cluster 1": "#A855F7",
            "Cluster 2": "#FFB703",
            "Cluster 3": "#FF4D8D"
        }

        hover_columns = [
            column for column in ["pl_name", "hostname"]
            if column in plot_data.columns
        ]

        fig_scatter = px.scatter(
            plot_data,
            x=x_axis,
            y=y_axis,
            color="Cluster",
            color_discrete_map=colors,
            hover_name=(
                "pl_name" if "pl_name" in plot_data.columns else None
            ),
            hover_data=hover_columns,
            title="Exoplanet Characteristics by ML Cluster",
            template="plotly_dark",
            opacity=0.8
        )

        fig_scatter.update_traces(
            marker=dict(size=8)
        )

        fig_scatter.update_xaxes(
            type="log",
            title=axis_labels[x_axis],
            color="white",
            gridcolor="#34416b"
        )

        fig_scatter.update_yaxes(
            type="log",
            title=axis_labels[y_axis],
            color="white",
            gridcolor="#34416b"
        )

        fig_scatter.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(12,18,45,0.8)",
            font=dict(color="white", size=13),
            title_font=dict(color="#55E6FF", size=20),
            legend_title_text="Planet Clusters",
            legend=dict(font=dict(color="white")),
            height=600
        )

        st.plotly_chart(
            fig_scatter,
            use_container_width=True
        )

    else:
        st.warning("No positive measurements available for this comparison.")

else:
    st.info("Not enough numerical measurements are available.")

# --------------------------------------------------
# 12. PLANET DATABASE
# --------------------------------------------------

st.subheader("🔍 Explore Planet Records")

display_columns = [
    column for column in [
        "pl_name",
        "hostname",
        "pl_rade",
        "pl_orbper",
        "st_teff",
        "pl_eqt",
        "cluster"
    ]
    if column in filtered.columns
]

st.dataframe(
    filtered[display_columns],
    use_container_width=True,
    hide_index=True
)


# --------------------------------------------------
# 13. INDIVIDUAL PLANET PROFILE
# --------------------------------------------------

st.subheader("🪐 Individual Planet Profile")

if "pl_name" in filtered.columns:

    planet_names = (
        filtered["pl_name"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    if planet_names:

        selected_planet = st.selectbox(
            "Select a planet",
            planet_names
        )

        planet = filtered[
            filtered["pl_name"].astype(str) == selected_planet
        ].iloc[0]

        st.markdown(
            f"<h3 style='color:#55e6ff;'>🌟 {selected_planet}</h3>",
            unsafe_allow_html=True
        )

        profile_columns = st.columns(3)

        profile_fields = [
            ("Host Star", "hostname"),
            ("Planet Radius", "pl_rade"),
            ("Orbital Period", "pl_orbper"),
            ("Star Temperature", "st_teff"),
            ("Equilibrium Temperature", "pl_eqt"),
            ("ML Cluster", "cluster")
        ]

        for index, (label, column) in enumerate(profile_fields):
            if column in planet.index:
                value = planet[column]

                if pd.isna(value):
                    value = "Not available"

                elif column == "cluster":
                    value = f"Cluster {int(value)}"

                elif isinstance(value, (int, float)):
                    value = f"{value:,.2f}"

                with profile_columns[index % 3]:
                    st.metric(label, value)


# --------------------------------------------------
# 14. MODEL METRICS DETAILS
# --------------------------------------------------

with st.expander("🧠 View Machine Learning Model Details"):

    st.write("**Algorithm:**", metrics.get("algorithm", "K-Means"))

    st.write("**Number of clusters:**", metrics.get("clusters", "N/A"))

    st.write("**Training samples:**", metrics.get("training_samples", "N/A"))

    st.write("**Features used:**", metrics.get("features", []))

    st.write("**Silhouette score:**", metrics.get("silhouette_score", "N/A"))

    st.write("**Cluster counts:**", metrics.get("cluster_counts", {}))


# --------------------------------------------------
# 15. DOWNLOAD RESULTS
# --------------------------------------------------

st.subheader("📥 Download Results")

csv_data = filtered.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Filtered Planet Dataset",
    data=csv_data,
    file_name="NASA_filtered_exoplanets.csv",
    mime="text/csv"
)


# --------------------------------------------------
# 16. FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    """
    <p style='text-align:center; color:#9ba9d6;'>
    NASA EXOPLANET EXPLORER |
    Powered by Python, Streamlit, Plotly and Scikit-learn
    </p>
    """,
    unsafe_allow_html=True
)
