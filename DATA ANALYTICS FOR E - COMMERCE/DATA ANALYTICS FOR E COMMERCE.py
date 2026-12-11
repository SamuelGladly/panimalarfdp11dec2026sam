import streamlit as st
import pandas as pd
import numpy as np
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
import plotly.express as px
import plotly.graph_objects as go

# --- Page Configuration ---
st.set_page_config(page_title="E-Commerce BI & Statistical Analytics", layout="wide")
st.title("📊 E-Commerce Business Intelligence & Statistical Analytics")
st.markdown(
    "Synthetic E-Commerce Sales Dataset & Statistical Modeling: **Central Tendency**, **Dispersion**, **Correlation**, and **Regression Analysis**."
)

# --- Sidebar Controls ---
st.sidebar.header("⚙️ Dataset & Filter Controls")
num_records = st.sidebar.slider("Number of Synthetic Records (Rows)", min_value=100, max_value=2000, value=500, step=50)
random_seed = st.sidebar.number_input("Random Seed", value=42, step=1)

# --- 1. Synthetic Dataset Generation ---
@st.cache_data
def generate_ecommerce_data(n_rows: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    categories = ["Electronics", "Fashion", "Home & Kitchen", "Beauty & Health", "Sports"]
    cat_price_ranges = {
        "Electronics": (150, 1200),
        "Fashion": (20, 200),
        "Home & Kitchen": (30, 400),
        "Beauty & Health": (15, 120),
        "Sports": (25, 350),
    }

    chosen_cats = rng.choice(categories, size=n_rows, p=[0.25, 0.30, 0.20, 0.15, 0.10])
    product_ids = [f"PROD-{rng.integers(1000, 9999)}" for _ in range(n_rows)]

    prices = []
    quantities = []

    for cat in chosen_cats:
        low, high = cat_price_ranges[cat]
        price = round(float(rng.uniform(low, high)), 2)
        prices.append(price)

        # Realistic inverse relationship: lower-priced items sell in slightly higher quantities
        base_qty = max(1, int(rng.normal(loc=12 - (price / 150), scale=2.5)))
        quantities.append(base_qty)

    # Customer Funnel Features (Selection -> Filter -> Cart -> Payment)
    product_selected = np.ones(n_rows, dtype=int)
    filter_applied = rng.choice([0, 1], size=n_rows, p=[0.35, 0.65])
    added_to_cart = rng.choice([0, 1], size=n_rows, p=[0.25, 0.75])

    payment_status = [
        str(rng.choice(["Completed", "Abandoned"], p=[0.80, 0.20])) if cart == 1 else "Not in Cart"
        for cart in added_to_cart
    ]

    total_revenue = [
        round(p * q, 2) if pay == "Completed" else 0.0
        for p, q, pay in zip(prices, quantities, payment_status)
    ]

    return pd.DataFrame({
        "Product_ID": product_ids,
        "Product_Category": chosen_cats,
        "Price": prices,
        "Quantity": quantities,
        "Product_Selected": product_selected,
        "Filter_Used": filter_applied,
        "Added_To_Cart": added_to_cart,
        "Payment_Status": payment_status,
        "Total_Revenue": total_revenue,
    })

raw_df = generate_ecommerce_data(num_records, int(random_seed))

# Interactive Category Filter
selected_categories = st.sidebar.multiselect(
    "Filter by Product Category",
    options=raw_df["Product_Category"].unique().tolist(),
    default=raw_df["Product_Category"].unique().tolist(),
)

only_completed = st.sidebar.checkbox("Analyze Completed Payments Only", value=True)

df = raw_df[raw_df["Product_Category"].isin(selected_categories)].copy()
if only_completed:
    df = df[df["Payment_Status"] == "Completed"]

if df.empty:
    st.warning("No records match your current filter criteria. Please adjust the sidebar filters.")
    st.stop()

# --- Dataset Display (Horizontal Sample View) ---
st.header("1️⃣ Synthetic E-Commerce Sales Dataset")
st.markdown(f"**Total Filtered Samples:** `{len(df)}` rows | **Features (Columns):** `{len(df.columns)}`")

col_info1, col_info2 = st.columns([2, 1])
with col_info1:
    st.subheader("Data Sample (Horizontal View)")
    st.dataframe(df.head(15), width="stretch")

with col_info2:
    st.subheader("Dataset Schema & Features")
    schema_df = pd.DataFrame({
        "Feature (Column)": df.columns,
        "Data Type": [str(dtype) for dtype in df.dtypes],
        "Non-Null Count": df.notnull().sum().values,
    })
    st.dataframe(schema_df, width="stretch", hide_index=True)

csv = df.to_csv(index=False).encode("utf-8")
st.download_button("📥 Download Synthetic Dataset (CSV)", data=csv, file_name="ecommerce_sales_data.csv", mime="text/csv")

st.divider()

# --- Statistical Helper Function ---
def compute_stats(series: pd.Series):
    mean_val = float(series.mean())
    median_val = float(series.median())
    mode_res = series.mode()
    mode_val = float(mode_res.iloc[0]) if not mode_res.empty else np.nan
    var_val = float(series.var(ddof=1))
    std_val = float(series.std(ddof=1))
    return mean_val, median_val, mode_val, var_val, std_val

p_mean, p_med, p_mode, p_var, p_std = compute_stats(df["Price"])
q_mean, q_med, q_mode, q_var, q_std = compute_stats(df["Quantity"])
r_mean, r_med, r_mode, r_var, r_std = compute_stats(df["Total_Revenue"])

# --- 2. Central Tendency & Dispersion ---
st.header("2️⃣ Measures of Central Tendency & Dispersion")

tab1, tab2 = st.tabs(["📊 Summary Metrics Table", "📈 Distribution Visualizations"])

with tab1:
    stats_summary = pd.DataFrame({
        "Metric": [
            "Mean (Average)",
            "Median (50th Percentile)",
            "Mode (Most Frequent)",
            "Variance (s²)",
            "Standard Deviation (s)",
        ],
        "Price ($)": [
            f"${p_mean:,.2f}",
            f"${p_med:,.2f}",
            f"${p_mode:,.2f}",
            f"{p_var:,.2f}",
            f"${p_std:,.2f}",
        ],
        "Quantity (Units)": [
            f"{q_mean:,.2f}",
            f"{q_med:,.2f}",
            f"{q_mode:,.0f}",
            f"{q_var:,.2f}",
            f"{q_std:,.2f}",
        ],
        "Total Revenue ($)": [
            f"${r_mean:,.2f}",
            f"${r_med:,.2f}",
            f"${r_mode:,.2f}",
            f"{r_var:,.2f}",
            f"${r_std:,.2f}",
        ],
    })
    st.table(stats_summary)

with tab2:
    c1, c2 = st.columns(2)
    with c1:
        fig_price = px.histogram(
            df, x="Price", nbins=30, marginal="box",
            title="Price Distribution (with Boxplot)", color_discrete_sequence=["#2E86C1"]
        )
        fig_price.add_vline(x=p_mean, line_dash="dash", line_color="red", annotation_text=f"Mean: ${p_mean:.1f}")
        fig_price.add_vline(x=p_med, line_dash="dot", line_color="green", annotation_text=f"Median: ${p_med:.1f}")
        st.plotly_chart(fig_price, width="stretch")

    with c2:
        fig_qty = px.histogram(
            df, x="Quantity", nbins=15, marginal="box",
            title="Quantity Distribution (with Boxplot)", color_discrete_sequence=["#28B463"]
        )
        fig_qty.add_vline(x=q_mean, line_dash="dash", line_color="red", annotation_text=f"Mean: {q_mean:.1f}")
        fig_qty.add_vline(x=q_med, line_dash="dot", line_color="orange", annotation_text=f"Median: {q_med:.1f}")
        st.plotly_chart(fig_qty, width="stretch")

st.divider()

# --- 3. Correlation Analysis ---
st.header("3️⃣ Correlation Analysis (Price vs. Quantity & Funnel Features)")

numeric_cols = ["Price", "Quantity", "Filter_Used", "Added_To_Cart", "Total_Revenue"]
corr_matrix = df[numeric_cols].corr(method="pearson")

pearson_r, p_value = stats.pearsonr(df["Price"], df["Quantity"])

col_corr1, col_corr2 = st.columns([1, 1.3])

with col_corr1:
    st.subheader("Price vs. Quantity Correlation")
    st.metric(label="Pearson Correlation Coefficient (r)", value=f"{pearson_r:.4f}")
    st.metric(label="P-Value (Statistical Significance)", value=f"{p_value:.4e}")

    if pearson_r < -0.3:
        strength = "Moderate-to-Strong Negative Correlation (Higher prices reduce unit demand)."
    elif pearson_r < 0:
        strength = "Weak Negative Correlation (Slight price sensitivity)."
    elif pearson_r > 0.3:
        strength = "Positive Correlation."
    else:
        strength = "Little to No Linear Correlation."

    st.info(f"**Interpretation:** {strength}")
    st.dataframe(corr_matrix.round(3), width="stretch")

with col_corr2:
    fig_heatmap = px.imshow(
        corr_matrix,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1, zmax=1,
        title="Feature Correlation Heatmap",
    )
    st.plotly_chart(fig_heatmap, width="stretch")

st.divider()

# --- 4. Regression Analysis ---
st.header("4️⃣ Simple Linear Regression Analysis (Predicting Quantity from Price)")

X = df[["Price"]].values
y = df["Quantity"].values

model = LinearRegression()
model.fit(X, y)
y_pred = model.predict(X)

slope = float(model.coef_[0])
intercept = float(model.intercept_)
r2 = float(r2_score(y, y_pred))
rmse = float(np.sqrt(mean_squared_error(y, y_pred)))

col_reg1, col_reg2 = st.columns([1, 1.5])

with col_reg1:
    st.subheader("Regression Model Equation")
    st.latex(rf"\text{{Quantity}} = {intercept:.4f} + ({slope:.5f} \times \text{{Price}})")

    m1, m2 = st.columns(2)
    m1.metric("Slope (β₁)", f"{slope:.5f}")
    m2.metric("Intercept (β₀)", f"{intercept:.2f}")

    m3, m4 = st.columns(2)
    m3.metric("R-Squared (R²)", f"{r2:.4f}")
    m4.metric("RMSE", f"{rmse:.2f} units")

    st.subheader("🔮 What-If Price Simulator")
    test_price = st.number_input("Enter a Product Price ($) to Predict Demand:", min_value=5.0, max_value=2000.0, value=150.0, step=10.0)
    predicted_qty = max(0.0, float(model.predict([[test_price]])[0]))
    predicted_rev = test_price * predicted_qty
    st.success(f"**Predicted Quantity:** `{predicted_qty:.2f}` units | **Est. Revenue:** `${predicted_rev:,.2f}`")

with col_reg2:
    fig_reg = go.Figure()
    fig_reg.add_trace(go.Scatter(
        x=df["Price"], y=df["Quantity"],
        mode="markers",
        name="Actual Orders",
        marker=dict(color="rgba(46, 134, 193, 0.5)", size=7),
    ))

    sorted_idx = np.argsort(df["Price"].values)
    fig_reg.add_trace(go.Scatter(
        x=df["Price"].values[sorted_idx],
        y=y_pred[sorted_idx],
        mode="lines",
        name="OLS Regression Line",
        line=dict(color="red", width=3),
    ))

    fig_reg.update_layout(
        title="Regression Fit: Product Price vs. Order Quantity",
        xaxis_title="Product Price ($)",
        yaxis_title="Quantity Purchased (Units)",
    )
    st.plotly_chart(fig_reg, width="stretch")