"""
DataPilot -- Streamlit frontend.

Talks to the FastAPI backend (app/main.py) over HTTP. Run the backend first:
    uvicorn app.main:app --reload --port 8000
Then run this:
    streamlit run streamlit_app.py
"""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

st.set_page_config(page_title="DataPilot", page_icon="🧭", layout="wide")

# ---------------------------------------------------------------------------
# Session state / config
# ---------------------------------------------------------------------------
if "session_id" not in st.session_state:
    st.session_state.session_id = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of (role, text) tuples

st.sidebar.title("🧭 DataPilot")
backend_url = st.sidebar.text_input("Backend URL", value="http://localhost:8000")

st.sidebar.divider()
uploaded_file = st.sidebar.file_uploader(
    "Upload a dataset", type=["csv", "tsv", "xlsx", "xls", "json", "parquet"]
)

if uploaded_file is not None:
    if st.sidebar.button("Upload & start session", type="primary", use_container_width=True):
        with st.spinner("Uploading..."):
            files = {"file": (uploaded_file.name, uploaded_file.getvalue())}
            resp = requests.post(f"{backend_url}/upload", files=files, timeout=60)
        if resp.status_code == 200:
            data = resp.json()
            st.session_state.session_id = data["session_id"]
            st.session_state.chat_history = []
            st.sidebar.success(f"Loaded {data['filename']} ({data['n_rows']} rows)")
        else:
            st.sidebar.error(f"Upload failed: {resp.text}")

if st.session_state.session_id:
    st.sidebar.caption(f"session_id: `{st.session_state.session_id[:8]}...`")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def api_get(path: str) -> dict | None:
    try:
        r = requests.get(f"{backend_url}{path}", timeout=60)
        r.raise_for_status()
        return r.json()
    except requests.RequestException as e:
        st.error(f"API error on GET {path}: {e}")
        return None


def api_post(path: str, json_body: dict) -> dict | None:
    try:
        r = requests.post(f"{backend_url}{path}", json=json_body, timeout=180)
        r.raise_for_status()
        return r.json()
    except requests.RequestException as e:
        st.error(f"API error on POST {path}: {e}")
        return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
st.title("DataPilot -- Agentic AI Data Scientist")

if not st.session_state.session_id:
    st.info("👈 Upload a dataset in the sidebar to get started.")
    st.stop()

sid = st.session_state.session_id
tab_overview, tab_quality, tab_stats, tab_corr, tab_ai = st.tabs(
    ["📋 Overview", "🔍 Data Quality", "📊 Statistics", "🔗 Correlations", "🤖 AI Analysis"]
)

# --- Overview tab ---
with tab_overview:
    summary = api_get(f"/session/{sid}/summary")
    if summary:
        c1, c2, c3 = st.columns(3)
        c1.metric("Rows", summary["n_rows"])
        c2.metric("Columns", summary["n_columns"])
        c3.metric("Memory", f"{summary['memory_usage_mb']} MB")

        st.subheader("Column types")
        dtype_df = pd.DataFrame(
            {"column": list(summary["dtypes"].keys()), "dtype": list(summary["dtypes"].values())}
        )
        st.dataframe(dtype_df, use_container_width=True, hide_index=True)

        st.subheader("Sample rows")
        st.dataframe(pd.DataFrame(summary["sample_rows"]), use_container_width=True)

# --- Data Quality tab ---
with tab_quality:
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Missing values")
        missing = api_get(f"/session/{sid}/missing")
        if missing:
            rows = missing["columns_with_missing"]
            if rows:
                mdf = pd.DataFrame(rows)
                fig = px.bar(
                    mdf, x="column", y="missing_pct",
                    labels={"missing_pct": "% missing", "column": "Column"},
                    title="Missing values by column (%)",
                    color="missing_pct", color_continuous_scale="Reds",
                )
                st.plotly_chart(fig, use_container_width=True)
                st.caption(f"{missing['total_missing_cells']} missing cells total")
            else:
                st.success("No missing values detected. ✅")

    with col2:
        st.subheader("Duplicate rows")
        dupes = api_get(f"/session/{sid}/duplicates")
        if dupes:
            fig = go.Figure(
                go.Indicator(
                    mode="number+gauge",
                    value=dupes["duplicate_pct"],
                    number={"suffix": "%"},
                    title={"text": "Duplicate rows"},
                    gauge={"axis": {"range": [0, 100]}, "bar": {"color": "orange"}},
                )
            )
            st.plotly_chart(fig, use_container_width=True)
            st.caption(f"{dupes['duplicate_row_count']} duplicate rows found")

    st.subheader("Outliers (IQR method)")
    outliers = api_get(f"/session/{sid}/outliers")
    if outliers and outliers.get("outlier_report"):
        odf = pd.DataFrame(outliers["outlier_report"]).T.reset_index().rename(columns={"index": "column"})
        if not odf.empty:
            fig = px.bar(
                odf, x="column", y="outlier_count",
                title="Outlier count per numeric column (IQR method)",
                color="outlier_pct", color_continuous_scale="Oranges",
            )
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(odf, use_container_width=True, hide_index=True)
        else:
            st.success("No numeric outliers detected. ✅")

# --- Statistics tab ---
with tab_stats:
    stats = api_get(f"/session/{sid}/stats")
    if stats:
        st.subheader("Numeric column statistics")
        num_stats = stats.get("numeric_statistics", [])
        if num_stats:
            st.dataframe(pd.DataFrame(num_stats), use_container_width=True, hide_index=True)
        else:
            st.info("No numeric columns in this dataset.")

        st.subheader("Categorical top values")
        cat = stats.get("categorical_top_values", {})
        if cat:
            cols = st.columns(min(3, len(cat)) or 1)
            for i, (colname, values) in enumerate(cat.items()):
                with cols[i % len(cols)]:
                    vdf = pd.DataFrame({"value": list(values.keys()), "count": list(values.values())})
                    fig = px.bar(vdf, x="value", y="count", title=f"Top values: {colname}")
                    st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("Explore a single column's distribution")
    summary = api_get(f"/session/{sid}/summary")
    if summary:
        column = st.selectbox("Column", summary["columns"])
        if column:
            dist = api_get(f"/session/{sid}/distribution/{column}")
            if dist and dist.get("type") == "numeric":
                counts = dist["histogram_counts"]
                edges = dist["histogram_bin_edges"]
                labels = [f"{edges[i]:.1f}-{edges[i+1]:.1f}" for i in range(len(counts))]
                fig = px.bar(x=labels, y=counts, labels={"x": column, "y": "count"},
                             title=f"Distribution of {column} (skew={dist['skewness']:.2f})")
                st.plotly_chart(fig, use_container_width=True)
            elif dist and dist.get("type") == "categorical":
                vc = dist["value_counts"]
                fig = px.pie(names=list(vc.keys()), values=list(vc.values()),
                             title=f"{column} (cardinality={dist['cardinality']})")
                st.plotly_chart(fig, use_container_width=True)

# --- Correlations tab ---
with tab_corr:
    corr = api_get(f"/session/{sid}/correlations")
    if corr and "correlation_matrix" in corr:
        cdf = pd.DataFrame(corr["correlation_matrix"]).set_index("column")
        fig = px.imshow(
            cdf, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
            title="Correlation matrix",
        )
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Strongest pairwise correlations")
        st.dataframe(pd.DataFrame(corr["top_correlated_pairs"]), use_container_width=True, hide_index=True)
    elif corr:
        st.info(corr.get("message", "Not enough numeric columns for correlation."))

# --- AI Analysis tab ---
with tab_ai:
    st.subheader("Run the autonomous agent")
    objective = st.text_area(
        "What should DataPilot focus on?",
        value="Check data quality before we use this for a revenue model, and tell me what stands out.",
    )
    if st.button("Analyze", type="primary"):
        with st.spinner("DataPilot is reasoning over your dataset..."):
            result = api_post("/analyze", {"session_id": sid, "objective": objective})
        if result:
            st.markdown(result["report_markdown"])
            with st.expander(f"🔧 Tool calls made ({len(result['tool_calls'])})"):
                for tc in result["tool_calls"]:
                    st.code(f"{tc['tool']}({tc['args']})", language="python")

    st.divider()
    st.subheader("Ask a follow-up question")
    for role, text in st.session_state.chat_history:
        with st.chat_message(role):
            st.markdown(text)

    user_msg = st.chat_input("Ask DataPilot about this dataset...")
    if user_msg:
        st.session_state.chat_history.append(("user", user_msg))
        with st.chat_message("user"):
            st.markdown(user_msg)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                result = api_post("/chat", {"session_id": sid, "message": user_msg})
            if result:
                st.markdown(result["reply_markdown"])
                st.session_state.chat_history.append(("assistant", result["reply_markdown"]))