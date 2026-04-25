import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from fpdf import FPDF

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="🤖 AI Demand Forecasting", layout="wide", page_icon="🤖")
st.title("🤖 AI Demand Forecasting Dashboard")
st.markdown("Upload your dataset, train models, and forecast future demand with AI!")

# ---------------- SIDEBAR ----------------
st.sidebar.header("Instructions & Options")
st.sidebar.write("""
1. Upload a CSV dataset.
2. Select features (X) and target (y).
3. Choose your model.
4. Train the model and visualize results.
5. Download predictions and report.
""")
model_choice = st.sidebar.selectbox("Select Model", ["Linear Regression", "Random Forest", "XGBoost"])

# ---------------- FILE UPLOAD ----------------
uploaded_file = st.file_uploader("📂 Upload your CSV dataset", type=["csv"])
if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.success("✅ File uploaded successfully!")

    # ---------------- TABS ----------------
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Data Preview", "🧠 Model Training", "🔮 Forecast", "📈 Analytics"])

    # ---------------- TAB 1: DATA PREVIEW ----------------
    with tab1:
        st.subheader("Dataset Preview")
        with st.expander("View full dataset"):
            st.dataframe(df.head(100))
        st.write("Descriptive Statistics:")
        st.dataframe(df.describe())
        st.write("Columns:", df.columns.tolist())

    # ---------------- DATE HANDLING ----------------
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
        df['Year'] = df['Date'].dt.year
        df['Month'] = df['Date'].dt.month
        df['Day'] = df['Date'].dt.day
        df = df.drop(columns=['Date'])

    # ---------------- CATEGORICAL ENCODING ----------------
    df = pd.get_dummies(df, drop_first=True)

    # ---------------- TAB 2: FEATURE & TARGET SELECTION ----------------
    with tab2:
        st.subheader("Select Features & Target")
        all_columns = df.columns.tolist()
        features = st.multiselect("Select Features (X)", options=all_columns)
        target = st.selectbox("Select Target (y)", options=all_columns)

    if features and target:
        X = df[features]
        y = df[target]

        # Train-Test Split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Train Model
        if st.button("🚀 Train Model"):
            with st.spinner("Training model..."):
                if model_choice == "Linear Regression":
                    model = LinearRegression()
                elif model_choice == "Random Forest":
                    model = RandomForestRegressor(n_estimators=100, random_state=42)
                else:
                    model = XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42, verbosity=0)

                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)

                # Metrics
                rmse = np.sqrt(mean_squared_error(y_test, y_pred))
                r2 = r2_score(y_test, y_pred)
                mae = mean_absolute_error(y_test, y_pred)
                mape = np.mean(np.abs((y_test - y_pred)/y_test))*100

                # KPI Cards
                kpi1, kpi2, kpi3, kpi4 = st.columns(4)
                kpi1.metric("RMSE", f"{rmse:.2f}")
                kpi2.metric("R² Score", f"{r2:.3f}")
                kpi3.metric("MAE", f"{mae:.2f}")
                kpi4.metric("MAPE (%)", f"{mape:.2f}")

                # ---------------- TAB 3: ACTUAL VS PREDICTED ----------------
                with tab3:
                    st.subheader("📈 Actual vs Predicted")
                    result = pd.DataFrame({"Actual": y_test.values, "Predicted": y_pred})
                    st.dataframe(result.head(20))
                    fig1 = px.line(result.reset_index(drop=True), title="Actual vs Predicted", markers=True)
                    st.plotly_chart(fig1, use_container_width=True)

                    # Feature Importance
                    if hasattr(model, "feature_importances_"):
                        fi = pd.DataFrame({"Feature": X.columns, "Importance": model.feature_importances_})
                        fi = fi.sort_values(by="Importance", ascending=False)
                        st.subheader("🔥 Feature Importance")
                        fig2 = px.bar(fi, x="Feature", y="Importance", title="Feature Importance")
                        st.plotly_chart(fig2, use_container_width=True)

                    # 7-Day Forecast
                    st.subheader("🔮 7-Day Forecast")
                    future_X = X.iloc[-1:].copy()
                    future_preds = []
                    future_dates = pd.date_range(end=pd.Timestamp.today(), periods=8)[1:]
                    for _ in range(7):
                        pred = model.predict(future_X)[0]
                        future_preds.append(pred)
                    forecast_df = pd.DataFrame({"Date": future_dates, "Forecast_Quantity": future_preds})
                    fig3 = px.line(forecast_df, x="Date", y="Forecast_Quantity", markers=True, title="7-Day Forecast")
                    st.plotly_chart(fig3, use_container_width=True)
                    st.dataframe(forecast_df)

                    # Pie Chart Distribution
                    categorical_cols = [c for c in df.columns if df[c].nunique() <= 10 and c != target]
                    if categorical_cols:
                        col_choice = st.selectbox("Select Column for Distribution", categorical_cols)
                        pie_data = df[col_choice].value_counts().reset_index()
                        pie_data.columns = [col_choice, "Count"]
                        fig4 = px.pie(pie_data, names=col_choice, values="Count", title=f"Distribution of {col_choice}")
                        st.plotly_chart(fig4, use_container_width=True)

                    # ---------------- DOWNLOAD OPTIONS ----------------
                    if st.button("💾 Download Predictions CSV"):
                        result.to_csv("Predictions.csv", index=False)
                        st.success("✅ Predictions saved as 'Predictions.csv'")

                    def generate_pdf():
                        pdf = FPDF()
                        pdf.add_page()
                        pdf.set_font("Arial", "B", 16)
                        pdf.cell(200, 10, txt="AI Demand Forecasting Report", ln=True, align="C")
                        pdf.set_font("Arial", size=12)
                        pdf.multi_cell(0, 10, txt=f"Model: {model_choice}\nRMSE: {rmse:.2f}\nR²: {r2:.3f}\nMAE: {mae:.2f}\nMAPE: {mape:.2f}\n\nForecast:\n{forecast_df.to_string(index=False)}")
                        pdf.output("Forecast_Report.pdf")

                    if st.button("📄 Download PDF Report"):
                        generate_pdf()
                        st.success("✅ Report saved as 'Forecast_Report.pdf'")
else:
    st.info("📁 Please upload a CSV file to begin.")
