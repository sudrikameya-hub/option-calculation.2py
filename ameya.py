"""
Advanced Streamlit Data Intelligence App
---------------------------------------
Features:
✅ Upload or use sample dataset
✅ Interactive filters & charts
✅ Auto EDA report (via ydata-profiling)
✅ Machine Learning: Regression / Classification
✅ Download filtered dataset
✅ Multi-page tab layout with responsive design
"""

import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
from ydata_profiling import ProfileReport
from streamlit_pandas_profiling import st_profile_report
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import r2_score, accuracy_score, classification_report

# Page setup
st.set_page_config(page_title="AI Data Explorer", layout="wide", page_icon="📊")

# ---------------- Sidebar ----------------
st.sidebar.title("⚙️ Controls")

data_source = st.sidebar.radio("Select Data Source:", ["📁 Upload CSV", "🧪 Use Sample Data"])

if data_source == "📁 Upload CSV":
    uploaded_file = st.sidebar.file_uploader("Upload your CSV", type=["csv"])
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        st.warning("Upload a CSV file to proceed.")
        st.stop()
else:
    np.random.seed(42)
    df = pd.DataFrame({
        "x1": np.random.randn(200),
        "x2": np.random.randn(200) * 2,
        "Category": np.random.choice(["A", "B", "C"], 200),
        "Target": np.random.choice([0, 1], 200)
    })

# ---------------- Tabs ----------------
tabs = st.tabs(["📊 Data Explorer", "📈 Dashboard", "🤖 ML Model", "🧠 EDA Insights"])

# ---------------- Data Explorer ----------------
with tabs[0]:
    st.header("📊 Data Explorer")
    st.dataframe(df.head(100))

    # Filters
    st.subheader("🔍 Filter Data")
    num_cols = list(df.select_dtypes(include=np.number).columns)
    cat_cols = list(df.select_dtypes(exclude=np.number).columns)
    filtered_df = df.copy()

    if cat_cols:
        selected_cat = st.selectbox("Filter by category", [None] + cat_cols)
        if selected_cat:
            options = st.multiselect("Select category values", df[selected_cat].unique())
            if options:
                filtered_df = filtered_df[filtered_df[selected_cat].isin(options)]

    if num_cols:
        selected_num = st.selectbox("Numeric column filter", [None] + num_cols)
        if selected_num:
            min_val, max_val = float(df[selected_num].min()), float(df[selected_num].max())
            range_val = st.slider("Select range", min_val, max_val, (min_val, max_val))
            filtered_df = filtered_df[(filtered_df[selected_num] >= range_val[0]) & (filtered_df[selected_num] <= range_val[1])]

    st.markdown("#### 📋 Filtered Data")
    st.dataframe(filtered_df)

    st.download_button(
        "⬇️ Download Filtered CSV",
        data=filtered_df.to_csv(index=False).encode("utf-8"),
        file_name="filtered_data.csv",
        mime="text/csv"
    )

# ---------------- Dashboard ----------------
with tabs[1]:
    st.header("📈 Dashboard")

    col1, col2, col3 = st.columns(3)
    col1.metric("Rows", len(df))
    col2.metric("Columns", df.shape[1])
    col3.metric("Missing Values", df.isna().sum().sum())

    st.subheader("📉 Visualization")
    chart_type = st.selectbox("Select Chart Type", ["Scatter", "Histogram", "Bar", "Line"])

    if chart_type == "Scatter":
        x, y = st.selectbox("X-axis", num_cols), st.selectbox("Y-axis", num_cols, index=min(1, len(num_cols)-1))
        chart = alt.Chart(df).mark_circle(size=60).encode(x=x, y=y, color="Category:N", tooltip=list(df.columns)).interactive()
        st.altair_chart(chart, use_container_width=True)

    elif chart_type == "Histogram":
        x = st.selectbox("Column", num_cols)
        chart = alt.Chart(df).mark_bar().encode(alt.X(x, bin=True), y="count()").interactive()
        st.altair_chart(chart, use_container_width=True)

    elif chart_type == "Bar":
        cat = st.selectbox("Category", cat_cols)
        y = st.selectbox("Numeric column", num_cols)
        chart = alt.Chart(df).mark_bar().encode(x=cat, y=f"mean({y})", color=cat)
        st.altair_chart(chart, use_container_width=True)

    elif chart_type == "Line":
        x = st.selectbox("X-axis", num_cols)
        y = st.selectbox("Y-axis", num_cols, index=min(1, len(num_cols)-1))
        chart = alt.Chart(df).mark_line(point=True).encode(x=x, y=y)
        st.altair_chart(chart, use_container_width=True)

# ---------------- ML Model ----------------
with tabs[2]:
    st.header("🤖 Machine Learning Playground")
    st.write("Run quick Regression or Classification models directly on your dataset.")

    model_type = st.radio("Select Model Type", ["Regression", "Classification"])
    target_col = st.selectbox("Select Target Column", df.columns)

    if target_col:
        X = df.drop(columns=[target_col])
        y = df[target_col]

        X = pd.get_dummies(X, drop_first=True)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        if model_type == "Regression":
            model = LinearRegression()
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            st.success(f"R² Score: {r2_score(y_test, preds):.4f}")
        else:
            model = LogisticRegression(max_iter=500)
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            st.success(f"Accuracy: {accuracy_score(y_test, preds):.4f}")
            st.text("Classification Report:")
            st.text(classification_report(y_test, preds))

# ---------------- EDA Insights ----------------
with tabs[3]:
    st.header("🧠 Automated EDA Insights")
    st.info("Generating a profiling report — please wait...")
    profile = ProfileReport(df, explorative=True, minimal=True)
    st_profile_report(profile)
