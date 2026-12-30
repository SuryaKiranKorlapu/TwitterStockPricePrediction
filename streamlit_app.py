
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from pathlib import Path

from app.data import load_dataset, build_sentiment
from app.models import (
    MODEL_NAMES,
    prepare_split,
    train_model,
    predict_price
)

# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Twitter Stock Price Prediction",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).parent
DATASET_PATH = BASE_DIR / "Dataset" / "tweets_dataset.csv"

# ==================================================
# 2. CUSTOM STYLING
# ==================================================

st.markdown("""
<style>
.stApp {
    background-color: #0f172a;
    color: #e2e8f0;
}
[data-testid="stMetric"] {
    background: #1e293b;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #334155;
}
h1, h2, h3 {
    color: #818cf8;
}
section[data-testid="stSidebar"] {
    background-color: #111827;
}
</style>
""", unsafe_allow_html=True)

# ==================================================
# 3. LOAD DATASET
# ==================================================

@st.cache_data(show_spinner=False)
def get_data(rows):
    raw = load_dataset(str(DATASET_PATH), rows)
    processed, source = build_sentiment(raw)
    return raw, processed, source


# ==================================================
# 4. SIDEBAR NAVIGATION
# ==================================================

st.sidebar.title("📈 Stock Prediction")

st.sidebar.caption("Twitter Sentiment Analytics")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Dataset Explorer",
        "Sentiment Analysis",
        "Model Training",
        "Stock Prediction",
        "About Project"
    ]
)

rows = st.sidebar.slider(
    "Dataset records",
    min_value=100,
    max_value=3653,
    value=3653,
    step=100
)

st.sidebar.divider()

st.sidebar.info(
    "Machine Learning | Twitter Sentiment | Stock Analysis"
)

# ==================================================
# 5. LOAD APPLICATION DATA
# ==================================================

st.title("📈 Twitter Stock Price Prediction")

st.caption(
    "Stock market analysis using Twitter sentiment and machine learning"
)

if not DATASET_PATH.exists():
    st.error("Dataset not found. Check your Dataset folder.")
    st.stop()

try:
    with st.spinner("Loading dataset and analysing sentiment..."):
        raw, data, source = get_data(rows)

except Exception as error:
    st.error(f"Unable to load dataset: {error}")
    st.stop()

st.caption(
    f"Records loaded: {len(data):,} | Sentiment source: {source}"
)

# ==================================================
# 6. DASHBOARD
# ==================================================

if page == "Dashboard":

    st.header("Project Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Records",
        f"{len(data):,}"
    )

    col2.metric(
        "Average Closing Price",
        f"{data['close_price'].mean():,.2f}"
    )

    col3.metric(
        "Positive Sentiment",
        f"{data['Positive'].mean():.2%}"
    )

    col4.metric(
        "Negative Sentiment",
        f"{data['Negative'].mean():.2%}"
    )

    st.divider()

    st.subheader("Stock Closing Price Trend")

    chart_data = data[["close_price"]].copy()
    chart_data.index = raw["Date"]

    st.line_chart(chart_data)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Sentiment Overview")

        sentiment_values = pd.DataFrame({
            "Sentiment": ["Positive", "Negative", "Neutral"],
            "Score": [
                data["Positive"].mean(),
                data["Negative"].mean(),
                data["Neutral"].mean()
            ]
        })

        st.bar_chart(
            sentiment_values.set_index("Sentiment")
        )

    with col2:
        st.subheader("Dataset Information")

        st.write("Total records:", len(raw))
        st.write("Total columns:", len(raw.columns))
        st.write("Sentiment processing:", source)

    st.subheader("Recent Dataset Records")

    st.dataframe(
        raw.tail(10),
        use_container_width=True
    )

# ==================================================
# 7. DATASET EXPLORER
# ==================================================

elif page == "Dataset Explorer":

    st.header("Dataset Explorer")

    st.write(
        "Explore the original Twitter stock market dataset."
    )

    st.write(f"Showing {len(raw):,} records.")

    st.dataframe(
        raw,
        use_container_width=True,
        height=500
    )

    st.download_button(
        "Download Dataset CSV",
        data=raw.to_csv(index=False),
        file_name="twitter_stock_dataset.csv",
        mime="text/csv"
    )

# ==================================================
# 8. SENTIMENT ANALYSIS
# ==================================================

elif page == "Sentiment Analysis":

    st.header("Twitter Sentiment Analysis")

    sentiment = pd.DataFrame({
        "Sentiment": [
            "Positive",
            "Negative",
            "Neutral"
        ],
        "Average Score": [
            data["Positive"].mean(),
            data["Negative"].mean(),
            data["Neutral"].mean()
        ]
    })

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Average Sentiment Scores")

        st.bar_chart(
            sentiment.set_index("Sentiment")
        )

    with col2:

        st.subheader("Sentiment Distribution")

        fig, ax = plt.subplots()

        ax.pie(
            sentiment["Average Score"],
            labels=sentiment["Sentiment"],
            autopct="%1.1f%%",
            startangle=90
        )

        ax.axis("equal")

        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Sentiment Data")

    st.dataframe(
        data.head(100),
        use_container_width=True
    )

# ==================================================
# 9. MACHINE LEARNING MODEL TRAINING
# ==================================================

elif page == "Model Training":

    st.header("Machine Learning Model Training")

    st.write(
        "Train and evaluate four machine learning regression models."
    )

    st.info(
        "The models use Positive, Negative and Neutral sentiment "
        "scores to estimate closing prices. Adjusted closing price "
        "is excluded to prevent target leakage."
    )

    selected_models = st.multiselect(
        "Select Machine Learning Models",
        MODEL_NAMES,
        default=MODEL_NAMES
    )

    col1, col2 = st.columns(2)

    with col1:

        test_size = st.slider(
            "Testing Data Percentage",
            min_value=10,
            max_value=40,
            value=20,
            step=5
        )

        rf_trees = st.slider(
            "Random Forest Estimators",
            min_value=50,
            max_value=300,
            value=100,
            step=50
        )

    with col2:

        svm_kernel = st.selectbox(
            "SVM Kernel",
            ["rbf", "linear", "poly"]
        )

        svm_c = st.slider(
            "SVM C Parameter",
            min_value=0.1,
            max_value=10.0,
            value=1.0
        )

    gb_estimators = st.slider(
        "Gradient Boosting Estimators",
        min_value=50,
        max_value=300,
        value=100,
        step=50
    )

    st.divider()

    if st.button(
        "🚀 Train Selected Models",
        type="primary",
        use_container_width=True
    ):

        if not selected_models:

            st.warning("Please select at least one model.")

        else:

            try:

                with st.spinner("Preparing training and testing data..."):

                    split = prepare_split(
                        data,
                        use_adj=False,
                        test_size=test_size / 100,
                        seed=42
                    )

                params = {
                    "svm_kernel": svm_kernel,
                    "svm_c": svm_c,
                    "rf_trees": rf_trees,
                    "gb_estimators": gb_estimators
                }

                results = {}

                progress = st.progress(0)

                for index, name in enumerate(selected_models):

                    with st.spinner(f"Training {name}..."):

                        result = train_model(
                            name,
                            params,
                            split
                        )

                        results[name] = result

                    progress.progress(
                        (index + 1) / len(selected_models)
                    )

                st.session_state["model_results"] = results
                st.session_state["model_split"] = split

                st.success("Model training completed successfully!")

            except Exception as error:

                st.error(f"Model training failed: {error}")

    # ----------------------------------------------
    # DISPLAY MODEL RESULTS
    # ----------------------------------------------

    if "model_results" in st.session_state:

        results = st.session_state["model_results"]

        st.divider()

        st.subheader("Model Performance Comparison")

        metrics = pd.DataFrame([
            {
                "Model": name,
                "RMSE": result["rmse"],
                "MAE": result["mae"],
                "R2 Score": result["r2"],
                "MAPE (%)": result["mape"],
                "Training Time (seconds)": result["seconds"]
            }
            for name, result in results.items()
        ])

        metrics = metrics.sort_values("RMSE")

        st.dataframe(
            metrics.round(4),
            use_container_width=True,
            hide_index=True
        )

        best_model = metrics.iloc[0]["Model"]

        st.success(
            f"Lowest RMSE among selected models: {best_model}"
        )

        st.subheader("RMSE Comparison")

        st.bar_chart(
            metrics.set_index("Model")[["RMSE"]]
        )

        st.subheader("Model Evaluation")

        selected_result = st.selectbox(
            "Select Model",
            list(results.keys())
        )

        result = results[selected_result]

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "RMSE",
            f"{result['rmse']:,.3f}"
        )

        col2.metric(
            "MAE",
            f"{result['mae']:,.3f}"
        )

        col3.metric(
            "R2 Score",
            f"{result['r2']:.4f}"
        )

        st.subheader("Actual vs Predicted Stock Prices")

        comparison = pd.DataFrame({
            "Actual Price": result["actual"],
            "Predicted Price": result["pred"]
        })

        st.line_chart(comparison)

        st.subheader("Feature Importance")

        importance = pd.DataFrame({
            "Feature": ["Positive", "Negative", "Neutral"],
            "Importance": result["importance"]
        })

        st.bar_chart(
            importance.set_index("Feature")
        )

        st.download_button(
            "Download Model Performance CSV",
            data=metrics.to_csv(index=False),
            file_name="model_performance.csv",
            mime="text/csv"
        )

# ==================================================
# 10. STOCK PRICE PREDICTION
# ==================================================

elif page == "Stock Prediction":

    st.header("Stock Price Prediction")

    st.write(
        "Estimate a stock closing price using a trained model "
        "and Twitter sentiment scores."
    )

    if "model_results" not in st.session_state:

        st.warning(
            "Please train at least one model in the Model Training "
            "page before making predictions."
        )

        st.info(
            "Go to Model Training → Select a model → Train Selected Models."
        )

    else:

        results = st.session_state["model_results"]
        split = st.session_state["model_split"]

        selected_model = st.selectbox(
            "Choose Prediction Model",
            list(results.keys())
        )

        st.subheader("Enter Sentiment Scores")

        st.caption(
            "Enter scores between 0 and 1. The three scores should "
            "ideally sum to approximately 1."
        )

        col1, col2, col3 = st.columns(3)

        with col1:

            positive = st.slider(
                "Positive Sentiment",
                0.0, 1.0, 0.20
            )

        with col2:

            negative = st.slider(
                "Negative Sentiment",
                0.0, 1.0, 0.10
            )

        with col3:

            neutral = st.slider(
                "Neutral Sentiment",
                0.0, 1.0, 0.70
            )

        total = positive + negative + neutral

        st.write(f"Total sentiment score: {total:.2f}")

        if st.button(
            "📈 Predict Stock Price",
            type="primary"
        ):

            if total <= 0:

                st.error("Sentiment scores cannot all be zero.")

            else:

                sentiment_row = [
                    positive,
                    negative,
                    neutral
                ]

                try:

                    prediction = predict_price(
                        results[selected_model],
                        split,
                        sentiment_row
                    )

                    st.success("Prediction generated successfully!")

                    st.metric(
                        "Estimated Closing Price",
                        f"{prediction:,.2f}"
                    )

                    st.caption(
                        f"Model used: {selected_model}"
                    )

                    st.warning(
                        "This is an experimental model estimate based "
                        "on sentiment inputs, not a live market quote "
                        "or guaranteed financial forecast."
                    )

                except Exception as error:

                    st.error(f"Prediction failed: {error}")

# ==================================================
# 11. ABOUT PROJECT
# ==================================================

elif page == "About Project":

    st.header("About This Project")

    st.write("""
    This project analyses Twitter news and sentiment data
    to study its relationship with stock market closing prices.

    ### Technologies

    - Python
    - Streamlit
    - Pandas and NumPy
    - Scikit-learn
    - VADER Sentiment Analysis
    - Matplotlib

    ### Machine Learning Models

    - Support Vector Machine (SVM)
    - Random Forest Regression
    - Linear Regression
    - Gradient Boosting Regression

    ### Features

    - Twitter sentiment analysis
    - Stock market dataset exploration
    - Machine learning model training
    - Model performance comparison
    - Stock price estimation
    - Interactive charts and reports

    **Note:** Predictions are experimental estimates based on
    historical dataset features. They are not guaranteed forecasts.
    """)

# ==================================================
# 12. FOOTER
# ==================================================

st.divider()

st.caption(
    "Twitter Stock Price Prediction | Python | Streamlit | Machine Learning"
)
