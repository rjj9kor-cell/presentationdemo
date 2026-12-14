import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ==========================================================
# 1. PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="AI House Price Prediction",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================================
# 2. CUSTOM CSS
# ==========================================================

st.markdown("""
<style>

.block-container {
    padding-top: 2rem;
    padding-bottom: 4rem;
    max-width: 1250px;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    text-align: center;
    color: #2563EB;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    font-size: 17px;
    color: #64748b;
    margin-bottom: 30px;
}

.step-heading {
    font-size: 25px;
    font-weight: 750;
    color: #2563EB;
    margin-top: 10px;
    margin-bottom: 12px;
}

.section-description {
    font-size: 15px;
    color: #64748b;
    margin-bottom: 20px;
}

.info-card {
    background-color: rgba(59, 130, 246, 0.08);
    border-left: 5px solid #3B82F6;
    padding: 16px;
    border-radius: 8px;
    margin: 15px 0;
}

.success-card {
    background-color: rgba(34, 197, 94, 0.10);
    border-left: 5px solid #22C55E;
    padding: 16px;
    border-radius: 8px;
    margin: 15px 0;
}

.result-card {
    background: linear-gradient(
        120deg,
        rgba(37, 99, 235, 0.15),
        rgba(14, 165, 233, 0.10)
    );
    border: 1px solid rgba(59, 130, 246, 0.35);
    border-radius: 15px;
    padding: 25px;
    text-align: center;
    margin: 20px 0;
}

.result-label {
    font-size: 17px;
    color: #64748b;
}

.result-value {
    font-size: 36px;
    font-weight: 800;
    color: #2563EB;
}

div[data-testid="stMetric"] {
    background-color: rgba(128, 128, 128, 0.08);
    padding: 15px;
    border-radius: 12px;
    border: 1px solid rgba(128, 128, 128, 0.20);
}

</style>
""", unsafe_allow_html=True)


# ==========================================================
# 3. HELPER FUNCTIONS
# ==========================================================

def section_heading(number, title, description):

    st.markdown(
        f"""
        <div class="step-heading">
            {number} &nbsp; {title}
        </div>
        <div class="section-description">
            {description}
        </div>
        """,
        unsafe_allow_html=True
    )


def information_box(message):

    st.markdown(
        f'<div class="info-card">{message}</div>',
        unsafe_allow_html=True
    )


def success_box(message):

    st.markdown(
        f'<div class="success-card">{message}</div>',
        unsafe_allow_html=True
    )


# ==========================================================
# 4. GENERATE SYNTHETIC DATASET
# ==========================================================

@st.cache_data
def generate_dataset():

    np.random.seed(42)

    records = 1200

    data = pd.DataFrame({

        "Area_sqft": np.random.randint(
            500, 3001, records
        ),

        "Bedrooms": np.random.randint(
            1, 6, records
        ),

        "Bathrooms": np.random.randint(
            1, 5, records
        ),

        "Age_years": np.random.randint(
            0, 41, records
        ),

        "Distance_km": np.random.uniform(
            1, 30, records
        )

    })

    noise = np.random.normal(0, 5, records)

    data["Price_lakhs"] = (
        12
        + 0.045 * data["Area_sqft"]
        + 3.5 * data["Bedrooms"]
        + 2.0 * data["Bathrooms"]
        - 0.35 * data["Age_years"]
        - 0.8 * data["Distance_km"]
        + noise
    ).clip(lower=10)

    return data


df = generate_dataset()


# Define features and target

FEATURES = [
    "Area_sqft",
    "Bedrooms",
    "Bathrooms",
    "Age_years",
    "Distance_km"
]

TARGET = "Price_lakhs"

X = df[FEATURES]

y = df[TARGET]


# ==========================================================
# 5. SIDEBAR - LEARNING JOURNEY
# ==========================================================

st.sidebar.title("🏠 AI / ML Learning Lab")

st.sidebar.markdown("---")

st.sidebar.subheader("📚 Learning Journey")

steps = [
    "01. Dataset",
    "02. Data Exploration",
    "03. Features & Target",
    "04. Train/Test Split",
    "05. Model Training",
    "06. Model Equation",
    "07. Predictions",
    "08. Model Evaluation",
    "09. Error Analysis",
    "10. New House Prediction"
]

for step in steps:
    st.sidebar.markdown(f"✓ {step}")

st.sidebar.markdown("---")

st.sidebar.info(
    "Algorithm: Multiple Linear Regression\n\n"
    "Dataset: 1,200 synthetic properties\n\n"
    "Language: Python"
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "Adjust the training/testing ratio in Step 04 "
    "to experiment with model performance."
)


# ==========================================================
# 6. MAIN TITLE
# ==========================================================

st.markdown(
    '<div class="main-title">'
    '🏠 AI House Price Prediction'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'An Interactive Machine Learning Demonstration using Python'
    '</div>',
    unsafe_allow_html=True
)

st.markdown("---")

st.markdown("""
### 🎯 What are we building?

In this project, we will train a Machine Learning model to
predict house prices using property details such as area,
bedrooms, bathrooms, property age and distance from the city centre.

**Our objective:** Teach a computer to learn patterns from
existing house data and predict the price of a new house.
""")

st.markdown("---")


# ==========================================================
# STEP 1: UNDERSTANDING THE DATASET
# ==========================================================

with st.container(border=True):

    section_heading(
        "01",
        "📂 Understanding the Dataset",
        "First, let's understand the data that our model will learn from."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Properties",
        f"{len(df):,}"
    )

    col2.metric(
        "Input Features",
        len(FEATURES)
    )

    col3.metric(
        "Average Price",
        f"₹{df[TARGET].mean():.2f} L"
    )

    st.markdown("#### 📋 Sample Dataset")

    st.code(
        df.head(10).to_string(index=False),
        language="text"
    )

    st.download_button(
        "⬇️ Download Dataset",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="house_price_dataset.csv",
        mime="text/csv"
    )

    with st.expander("🔍 Understand the dataset columns"):

        st.markdown("""
        | Feature | Meaning |
        |---|---|
        | Area_sqft | House area in square feet |
        | Bedrooms | Number of bedrooms |
        | Bathrooms | Number of bathrooms |
        | Age_years | Age of the property |
        | Distance_km | Distance from city centre |
        | Price_lakhs | Actual house price in lakhs |
        """)

    information_box(
        "💡 <b>Remember:</b> Each row represents one house. "
        "The first five columns are inputs, and the last column "
        "is the value we want to predict."
    )


# ==========================================================
# STEP 2: DATA EXPLORATION
# ==========================================================

st.markdown("")

with st.container(border=True):

    section_heading(
        "02",
        "📊 Exploring the Data",
        "Let's visually understand how different features relate to house prices."
    )

    selected_feature = st.selectbox(
        "Select a feature:",
        FEATURES
    )

    fig, ax = plt.subplots(figsize=(9, 4.5))

    ax.scatter(
        df[selected_feature],
        df[TARGET],
        alpha=0.5
    )

    ax.set_xlabel(selected_feature)
    ax.set_ylabel("Price (₹ Lakhs)")
    ax.set_title(
        f"{selected_feature} vs House Price"
    )

    ax.grid(alpha=0.2)

    st.pyplot(fig)
    plt.close(fig)

    information_box(
        "💡 <b>Observation:</b> Look for patterns in the graph. "
        "For example, larger houses generally tend to have higher "
        "prices in this synthetic dataset."
    )


# ==========================================================
# STEP 3: FEATURES AND TARGET
# ==========================================================

st.markdown("")

with st.container(border=True):

    section_heading(
        "03",
        "🧩 Separating Features and Target",
        "We separate the input variables from the output we want to predict."
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("#### Input Features (X)")

        st.code(
            X.head(5).to_string(index=False),
            language="text"
        )

    with col2:

        st.markdown("#### Target Values (y)")

        st.code(
            y.head(5).to_string(index=False),
            language="text"
        )

    st.markdown("#### Python Code")

    st.code(
        'X = df[FEATURES]\ny = df["Price_lakhs"]',
        language="python"
    )

    information_box(
        "💡 <b>Simple explanation:</b> X contains the information "
        "the model uses to make predictions. y contains the actual "
        "prices that the model learns to predict."
    )


# ==========================================================
# STEP 4: INTERACTIVE TRAINING AND TESTING SPLIT
# ==========================================================

st.markdown("")

with st.container(border=True):

    section_heading(
        "04",
        "✂️ Interactive Training and Testing Split",
        "Adjust the data split and immediately observe how it affects "
        "model performance. All results are displayed here."
    )

    st.markdown("### ⚙️ Adjust Dataset Split")

    test_percentage = st.slider(
        "Select Testing Data Percentage",
        min_value=10,
        max_value=40,
        value=20,
        step=5,
        key="step4_test_split"
    )

    train_percentage = 100 - test_percentage

    # ------------------------------------------------------
    # SPLIT DATA
    # ------------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_percentage / 100,
        random_state=42
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "🟢 Training Data",
        f"{train_percentage}%",
        f"{len(X_train)} records"
    )

    col2.metric(
        "🔵 Testing Data",
        f"{test_percentage}%",
        f"{len(X_test)} records"
    )

    # ------------------------------------------------------
    # VISUAL DISTRIBUTION
    # ------------------------------------------------------

    st.markdown("### 📊 Dataset Distribution")

    fig, ax = plt.subplots(figsize=(9, 2.5))

    ax.barh(
        ["Dataset"],
        [train_percentage],
        label=f"Training ({train_percentage}%)"
    )

    ax.barh(
        ["Dataset"],
        [test_percentage],
        left=[train_percentage],
        label=f"Testing ({test_percentage}%)"
    )

    ax.set_xlim(0, 100)
    ax.set_xlabel("Percentage")
    ax.set_title("Training vs Testing Distribution")

    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, -0.65),
        ncol=2
    )

    st.pyplot(fig)
    plt.close(fig)

    # ------------------------------------------------------
    # TRAIN MODEL FOR THIS SELECTED SPLIT
    # ------------------------------------------------------

    split_model = LinearRegression()

    split_model.fit(X_train, y_train)

    # Predictions

    train_predictions = split_model.predict(X_train)

    test_predictions = split_model.predict(X_test)

    # ------------------------------------------------------
    # TRAINING METRICS
    # ------------------------------------------------------

    train_mae = mean_absolute_error(
        y_train,
        train_predictions
    )

    train_mse = mean_squared_error(
        y_train,
        train_predictions
    )

    train_rmse = np.sqrt(train_mse)

    train_r2 = r2_score(
        y_train,
        train_predictions
    )

    # ------------------------------------------------------
    # TESTING METRICS
    # ------------------------------------------------------

    test_mae = mean_absolute_error(
        y_test,
        test_predictions
    )

    test_mse = mean_squared_error(
        y_test,
        test_predictions
    )

    test_rmse = np.sqrt(test_mse)

    test_r2 = r2_score(
        y_test,
        test_predictions
    )

    # ------------------------------------------------------
    # PERFORMANCE COMPARISON
    # ------------------------------------------------------

    st.markdown("---")

    st.markdown(
        "### 🔬 Model Performance for Selected Split"
    )

    st.caption(
        "These metrics are recalculated automatically whenever "
        "you change the slider."
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("#### 🟢 Training Performance")

        st.metric(
            "Training MAE",
            f"₹{train_mae:.2f} L"
        )

        st.metric(
            "Training RMSE",
            f"₹{train_rmse:.2f} L"
        )

        st.metric(
            "Training R²",
            f"{train_r2:.4f}"
        )

    with col2:

        st.markdown("#### 🔵 Testing Performance")

        st.metric(
            "Testing MAE",
            f"₹{test_mae:.2f} L"
        )

        st.metric(
            "Testing RMSE",
            f"₹{test_rmse:.2f} L"
        )

        st.metric(
            "Testing R²",
            f"{test_r2:.4f}"
        )

    # ------------------------------------------------------
    # R2 COMPARISON GRAPH
    # ------------------------------------------------------

    st.markdown("### 📈 Training vs Testing R² Comparison")

    fig, ax = plt.subplots(figsize=(8, 4))

    ax.bar(
        ["Training", "Testing"],
        [train_r2, test_r2]
    )

    ax.set_ylabel("R² Score")
    ax.set_ylim(0, 1.05)

    ax.set_title(
        "Training vs Testing R² Score"
    )

    ax.grid(axis="y", alpha=0.2)

    st.pyplot(fig)
    plt.close(fig)

    # ------------------------------------------------------
    # AUTOMATIC MODEL ANALYSIS
    # ------------------------------------------------------

    st.markdown("### 🧠 Automatic Model Analysis")

    r2_difference = train_r2 - test_r2

    if train_r2 < 0.5 and test_r2 < 0.5:

        st.warning(
            "Both training and testing R² scores are relatively low. "
            "The model may not be capturing the underlying patterns well."
        )

    elif r2_difference > 0.15:

        st.warning(
            "Training performance is considerably better than testing "
            "performance. This may indicate overfitting or sensitivity "
            "to the selected split."
        )

    elif r2_difference > 0.05:

        st.info(
            "Training performance is better than testing performance, "
            "but the difference is moderate."
        )

    else:

        st.success(
            "Training and testing performance are relatively close. "
            "The model appears to generalize reasonably well on this split."
        )

    information_box(
        "💡 <b>Experiment:</b> Try 60:40, 70:30, 80:20 and 90:10. "
        "Observe how the record counts, MAE, RMSE and R² scores "
        "change immediately."
    )

    # ------------------------------------------------------
    # PYTHON IMPLEMENTATION
    # ------------------------------------------------------

    with st.expander("💻 View Python Code Behind This Experiment"):

        st.code(
            """
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=test_percentage / 100,
    random_state=42
)

model = LinearRegression()

model.fit(X_train, y_train)

predictions = model.predict(X_test)

r2 = r2_score(y_test, predictions)
            """,
            language="python"
        )


# ==========================================================
# STEP 5: MODEL TRAINING
# ==========================================================

st.markdown("")

with st.container(border=True):

    section_heading(
        "05",
        "🤖 Training the Machine Learning Model",
        "Now let's understand the algorithm that was trained using "
        "the selected data split."
    )

    # Reuse the model trained in Step 04

    model = split_model

    y_train_pred = train_predictions

    y_pred = test_predictions

    st.markdown("#### Algorithm: Multiple Linear Regression")

    st.latex(
        r"\hat{y}=b_0+b_1X_1+b_2X_2+\cdots+b_nX_n"
    )

    st.code(
        """
model = LinearRegression()

model.fit(X_train, y_train)
        """,
        language="python"
    )

    success_box(
        "✅ <b>Model trained successfully!</b><br>"
        f"The model was trained using {len(X_train)} records "
        f"and evaluated using {len(X_test)} testing records."
    )

    information_box(
        "💡 <b>What happens during training?</b> "
        "The algorithm learns coefficients and an intercept "
        "that minimize squared prediction errors on the training dataset."
    )


# ==========================================================
# STEP 6: LEARNED EQUATION
# ==========================================================

st.markdown("")

with st.container(border=True):

    section_heading(
        "06",
        "🧮 Understanding the Learned Equation",
        "Let's see what values the model learned during training."
    )

    equation = f"Price = {model.intercept_:.3f}"

    for feature, coefficient in zip(FEATURES, model.coef_):

        sign = "+" if coefficient >= 0 else "-"

        equation += (
            f" {sign} {abs(coefficient):.4f} × {feature}"
        )

    st.markdown("#### Model's Learned Equation")

    st.code(
        equation,
        language="text"
    )

    coefficient_df = pd.DataFrame({
        "Feature": FEATURES,
        "Coefficient": model.coef_
    })

    st.markdown("#### Coefficient Values")

    st.code(
        coefficient_df.round(4).to_string(index=False),
        language="text"
    )

    information_box(
        "💡 <b>How to understand coefficients?</b> "
        "A positive coefficient increases the prediction as its "
        "feature increases. A negative coefficient decreases it, "
        "assuming other features remain constant."
    )


# ==========================================================
# STEP 7: ACTUAL VS PREDICTED PRICES
# ==========================================================

st.markdown("")

with st.container(border=True):

    section_heading(
        "07",
        "🔮 Actual vs Predicted Prices",
        "Let's compare the model's predictions with actual target values."
    )

    comparison = pd.DataFrame({

        "Actual Price": y_test.values,

        "Predicted Price": y_pred

    })

    comparison["Absolute Error"] = abs(
        comparison["Actual Price"]
        - comparison["Predicted Price"]
    )

    st.markdown("#### Prediction Comparison")

    st.code(
        comparison.head(10).round(2).to_string(index=False),
        language="text"
    )

    st.code(
        "y_pred = model.predict(X_test)",
        language="python"
    )

    information_box(
        "💡 <b>What are we checking?</b> "
        "We compare the predicted price with the actual price. "
        "The difference between them is the prediction error."
    )


# ==========================================================
# STEP 8: MODEL EVALUATION
# ==========================================================

st.markdown("")

with st.container(border=True):

    section_heading(
        "08",
        "📈 Evaluating Model Performance",
        "Understand how accurately the model predicts prices "
        "on the testing dataset."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "MAE",
        f"₹{test_mae:.2f} L"
    )

    col2.metric(
        "MSE",
        f"{test_mse:.2f}"
    )

    col3.metric(
        "RMSE",
        f"₹{test_rmse:.2f} L"
    )

    col4.metric(
        "R² Score",
        f"{test_r2:.4f}"
    )

    with st.expander("📖 Understand the evaluation metrics"):

        st.markdown("""
        **1. MAE – Mean Absolute Error**

        Average absolute difference between actual and predicted prices.

        **2. MSE – Mean Squared Error**

        Average of squared prediction errors.

        **3. RMSE – Root Mean Squared Error**

        Square root of MSE. It is expressed in the same unit as price.

        **4. R² Score – Coefficient of Determination**

        Measures how much of the variation in test prices is explained
        by the model. A value closer to 1 generally indicates a better fit.
        """)

    st.markdown("#### Actual vs Predicted Graph")

    fig, ax = plt.subplots(figsize=(8, 4.5))

    ax.scatter(
        y_test,
        y_pred,
        alpha=0.5
    )

    minimum = min(y_test.min(), y_pred.min())

    maximum = max(y_test.max(), y_pred.max())

    ax.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--"
    )

    ax.set_xlabel("Actual Price (₹ Lakhs)")

    ax.set_ylabel("Predicted Price (₹ Lakhs)")

    ax.set_title("Actual vs Predicted Prices")

    ax.grid(alpha=0.2)

    st.pyplot(fig)
    plt.close(fig)

    information_box(
        "💡 <b>Graph interpretation:</b> "
        "Points closer to the diagonal line represent more "
        "accurate predictions."
    )


# ==========================================================
# STEP 9: RESIDUAL ANALYSIS
# ==========================================================

st.markdown("")

with st.container(border=True):

    section_heading(
        "09",
        "🔍 Prediction Error Analysis",
        "Residual analysis helps us understand where the model makes mistakes."
    )

    residuals = y_test.values - y_pred

    fig, ax = plt.subplots(figsize=(8, 4.5))

    ax.scatter(
        y_pred,
        residuals,
        alpha=0.5
    )

    ax.axhline(
        y=0,
        linestyle="--"
    )

    ax.set_xlabel("Predicted Price (₹ Lakhs)")

    ax.set_ylabel("Residual (₹ Lakhs)")

    ax.set_title("Residual Plot")

    ax.grid(alpha=0.2)

    st.pyplot(fig)
    plt.close(fig)

    st.latex(
        r"\text{Residual}="
        r"\text{Actual Price}-\text{Predicted Price}"
    )

    information_box(
        "💡 <b>Interpretation:</b> Residuals scattered around zero "
        "without a strong pattern are generally desirable. "
        "Visible patterns can indicate that the model is missing "
        "some relationships in the data."
    )


# ==========================================================
# STEP 10: NEW HOUSE PRICE PREDICTION
# ==========================================================

st.markdown("")

with st.container(border=True):

    section_heading(
        "10",
        "🏡 Predict the Price of a New House",
        "Enter property details and let the trained model predict its price."
    )

    st.markdown("#### Enter House Details")

    with st.form("house_prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            area = st.slider(
                "📐 House Area (sqft)",
                500,
                3000,
                1400,
                50
            )

            bedrooms = st.selectbox(
                "🛏️ Number of Bedrooms",
                [1, 2, 3, 4, 5],
                index=1
            )

            bathrooms = st.selectbox(
                "🚿 Number of Bathrooms",
                [1, 2, 3, 4],
                index=1
            )

        with col2:

            age = st.slider(
                "🏗️ Property Age (years)",
                0,
                40,
                5
            )

            distance = st.slider(
                "📍 Distance from City Centre (km)",
                1.0,
                30.0,
                8.0,
                0.5
            )

        submitted = st.form_submit_button(
            "🚀 Predict House Price",
            use_container_width=True
        )

    if submitted:

        new_house = pd.DataFrame(
            [[area, bedrooms, bathrooms, age, distance]],
            columns=FEATURES
        )

        predicted_price = model.predict(new_house)[0]

        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-label">
                    🏠 Estimated House Price
                </div>
                <div class="result-value">
                    ₹{predicted_price:.2f} Lakhs
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown("#### Your House Details")

        st.code(
            new_house.to_string(index=False),
            language="text"
        )

        st.success(
            "🎉 Prediction completed successfully!"
        )

        st.caption(
            "This is an educational estimate based on synthetic "
            "data, not a real property valuation."
        )


# ==========================================================
# FINAL SUMMARY
# ==========================================================

st.markdown("")

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; padding:25px;">

    <h2>🎓 Congratulations!</h2>

    <h4>You have completed a Machine Learning project.</h4>

    <p>
    Dataset → Exploration → Training → Prediction → Evaluation
    </p>

    <p>
    <b>Technologies:</b>
    Python | Pandas | NumPy | Matplotlib |
    Scikit-learn | Streamlit
    </p>

    </div>
    """,
    unsafe_allow_html=True
)
