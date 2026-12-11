
import importlib
import sys
from pathlib import Path

try:
    st = importlib.import_module("streamlit")
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "Streamlit is not installed. Install it with: "
        f"{sys.executable} -m pip install streamlit"
    ) from exc

import pandas as pd
import joblib


# Project folder paths
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "car_price_model.pkl"
PREPROCESSOR_PATH = BASE_DIR / "preprocessor.pkl"
DATASET_PATH = BASE_DIR / "dataset" / "used_car_dataset_5000_records.csv"
IMAGE_PATH = BASE_DIR / "car_reference.png"


# Page configuration
st.set_page_config(
    page_title="Used Car Price Prediction",
    page_icon="🚗",
    layout="wide"
)


# Button and title design
st.markdown("""
<style>
.stFormSubmitButton button {
    background-color: #60A5FA !important;
    color: white !important;
    font-size: 17px !important;
    font-weight: bold !important;
    border-radius: 10px !important;
    border: none !important;
    padding: 12px 25px !important;
}

.stFormSubmitButton button:hover {
    background-color: #3B82F6 !important;
    color: white !important;
}

h1 {
    font-size: 42px !important;
    font-weight: 800 !important;
    color: white !important;
    background-color: #0B2D5C;
    padding: 20px;
    border-radius: 12px;
    text-align: center;
    margin-bottom: 25px;
}
</style>
""", unsafe_allow_html=True)


# Check required files
required_files = [
    MODEL_PATH,
    PREPROCESSOR_PATH,
    DATASET_PATH
]

for file_path in required_files:
    if not file_path.exists():
        st.error(f"Required file not found: {file_path.name}")
        st.stop()


# Load compressed model and preprocessor
try:
    model = joblib.load(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)

except Exception as exc:
    st.error(f"Unable to load model files: {exc}")
    st.stop()


# Load dataset
df = pd.read_csv(
    DATASET_PATH,
    sep="\t"
)


# Clean dataset values
df["Brand"] = df["Brand"].astype(str).str.strip()
df["Model"] = df["Model"].astype(str).str.strip()


# Website title
st.title("Used Car Price Prediction")

if IMAGE_PATH.exists():
    st.image(str(IMAGE_PATH), width=800)

st.write("Enter your car details to estimate its selling price.")


# Brand and Model selection
st.subheader("Car Details")

brand = st.selectbox(
    "Brand",
    sorted(df["Brand"].unique()),
    key="selected_brand"
)


# Filter models based on selected brand
filtered_models = sorted(
    df.loc[df["Brand"] == brand, "Model"].dropna().unique()
)

car_model = st.selectbox(
    "Model",
    filtered_models,
    key="selected_model"
)


# Input form
with st.form("car_details_form"):

    col1, col2 = st.columns(2)

    with col1:

        # Manufacturing year
        year = st.number_input(
            "Manufacturing Year",
            min_value=int(df["Year"].min()),
            max_value=int(df["Year"].max()),
            value=int(df["Year"].median()),
            step=1
        )

        # Kilometres driven
        km = st.number_input(
            "Kilometres Driven",
            min_value=0,
            max_value=int(df["Km_Driven"].max()),
            value=int(df["Km_Driven"].median()),
            step=1000
        )

        fuel = st.selectbox(
            "Fuel Type",
            sorted(df["Fuel_Type"].unique())
        )

        transmission = st.selectbox(
            "Transmission",
            sorted(df["Transmission"].unique())
        )

        owner = st.selectbox(
            "Owner Type",
            sorted(df["Owner_Type"].unique())
        )

    with col2:

        mileage = st.number_input(
            "Mileage",
            min_value=0.0,
            max_value=float(df["Mileage"].max()),
            value=float(df["Mileage"].median()),
            step=0.1
        )

        engine = st.number_input(
            "Engine CC",
            min_value=0,
            max_value=int(df["Engine_CC"].max()),
            value=int(df["Engine_CC"].median()),
            step=50
        )

        city = st.selectbox(
            "City",
            sorted(df["City"].unique())
        )

        condition = st.selectbox(
            "Condition",
            sorted(df["Condition"].unique())
        )

        accident = st.selectbox(
            "Accident History",
            sorted(df["Accident_History"].unique())
        )

    submit = st.form_submit_button("Predict Car Price")


# Prediction
if submit:

    input_data = pd.DataFrame([{
        "Brand": brand,
        "Model": car_model,
        "Year": year,
        "Km_Driven": km,
        "Fuel_Type": fuel,
        "Transmission": transmission,
        "Owner_Type": owner,
        "Mileage": mileage,
        "Engine_CC": engine,
        "City": city,
        "Condition": condition,
        "Accident_History": accident
    }])

    try:

        # Preprocess input data
        encoded_data = preprocessor.transform(input_data)

        # Predict car price
        predicted_price = model.predict(encoded_data)[0]

        # Convert price into lakhs
        predicted_price_lakhs = predicted_price / 100000

        # Display result
        st.success("Price Prediction Completed!")

        st.subheader("Car Price Estimation")

        st.metric(
            label="Estimated Selling Price",
            value=f"₹ {predicted_price_lakhs:.2f} Lakhs"
        )

        # Display selected car details
        st.write("### Selected Car Details")

        result_col1, result_col2 = st.columns(2)

        with result_col1:
            st.write(f"**Brand:** {brand}")
            st.write(f"**Model:** {car_model}")
            st.write(f"**Manufacturing Year:** {year}")
            st.write(f"**Kilometres Driven:** {km:,}")

        with result_col2:
            st.write(f"**Fuel Type:** {fuel}")
            st.write(f"**Transmission:** {transmission}")
            st.write(f"**Engine CC:** {engine}")
            st.write(f"**City:** {city}")

        st.info(
            f"Estimated price: ₹ {predicted_price:,.0f} "
            f"(₹ {predicted_price_lakhs:.2f} Lakhs)"
        )

        st.caption(
            "Note: This is an estimated price based on the available dataset. "
            "Actual market price may vary."
        )

    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
