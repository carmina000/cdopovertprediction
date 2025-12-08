import streamlit as st
import pickle
import numpy as np
import base64

st.set_page_config(
    page_title="Poverty Prediction - CDO",
    page_icon="📊",
    layout="wide"
)

def add_bg_from_local(image_file):
    with open(image_file, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()
    css = f"""
    <style>
    .stApp {{
        background-image: url("data:image/jpg;base64,{encoded}");
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)

add_bg_from_local("churvabels.jpg")


# Set page config
st.set_page_config(
    page_title="Poverty Prediction - Cagayan de Oro City",
    page_icon="📊",
    layout="wide"
)


@st.cache_resource
def load_model():
    try:
        with open('models/poverty_model_20251208_012928.pkl', 'rb') as f:
            model_data = pickle.load(f)
            if isinstance(model_data, dict) and 'model' in model_data:
                return model_data['model']
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None

model = load_model()


st.markdown("""
<style>

    /* White clean metric text */
    .big-font {
        font-size: 1.5rem !important;
        font-weight: bold;
        text-align: center;
        background: white;
        color: black;
    }

    /* Metric cards */
    .metric-card {
        background: white;
        border-radius: 10px;
        padding: 20px;
        margin: 10px 0;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        text-align: center;
    }

    .metric-card div:first-child {
        margin-bottom: 10px;
        font-size: 0.9rem;
        color: #666;
        background: white;
    }

    /* Predict button */
    .stButton>button {
        background-color: #1E88E5 !important;
        color: white !important;
        border-radius: 5px;
        padding: 0.5rem 2rem;
        font-weight: bold;
        width: 100%;
        margin: 20px auto;
        display: block;
    }

    /* All headings white background */
    .stMarkdown h1, .stMarkdown h2, .stMarkdown h3,
    .title-text {
        text-align: center;
        background: white;
        color: black;
        border-radius: 10px;
    }

    /* Inputs */
    .stNumberInput, .stSelectbox {
        margin: 0 0 1.5rem 0 !important;
        padding: 0 10px !important;
        background: white !important;
        width: 100% !important;
    }
    
    /* Input labels */
    .stNumberInput > label, .stSelectbox > label {
        margin-bottom: 8px !important;
        font-weight: 500 !important;
        color: #333 !important;
    }
    
    /* Input fields */
    .stNumberInput input, .stSelectbox select {
        padding: 10px 12px !important;
        border-radius: 6px !important;
        border: 1px solid #ddd !important;
        width: 100% !important;
        box-sizing: border-box !important;
    }

    /* Form container */
    .stForm {
        max-width: 1200px !important;
        width: 100% !important;
        margin: 0 auto !important;
        padding: 30px !important;
        background: white !important;
        border-radius: 10px !important;
        box-shadow: 0 4px 12px rgba(0,0,0,0.15) !important;
    }
    
    @media (min-width: 1200px) {
        .stForm {
            width: 100% !important;
            max-width: 1400px !important;
            padding: 40px !important;
        }
    }

    /* Make the whole content box solid white */
    .main .block-container {
        background: white !important;
        padding: 2.5rem 2rem !important;
        border-radius: 15px !important;
        box-shadow: 0 6px 16px rgba(0,0,0,0.25) !important;
        max-width: 1600px !important;
        width: 98% !important;
        margin: 0 auto !important;
    }

    @media (min-width: 1200px) {
        .main .block-container {
            padding: 3rem !important;
            max-width: 1200px !important;
        }
    }

    [data-testid="stAppViewContainer"] > .main > div {
        background: white !important;
        border-radius: 20px;
        padding: 1.5rem !important;
        margin: 1rem !important;
        box-shadow: 0 6px 20px rgba(0,0,0,0.25);
        max-width: 100% !important;
    }
    .prediction-label {
        font-size: 1.1rem;
        font-weight: normal;
        color: black;
        background: white;
        padding: 1rem;
        width: 100%;
        box-sizing: border-box;
        text-align: left;
        margin: 0 0 1rem 0;
        border-radius: 6px;
        display: inline-block;
        box-shadow: 0 3px 10px rgba(0,0,0,0.1);
    }



</style>
""", unsafe_allow_html=True)

# Title
st.markdown('<h1 class="title-text">POVERTY PREDICTION</h1>', unsafe_allow_html=True)
st.markdown("### Cagayan de Oro City")

# Summary Statistics
col1, col2, col3 = st.columns(3)
with col1:
    st.markdown("""
    <div class="metric-card">
        <div>AVG POVERTY RATE</div>
        <div class="big-font">31.2%</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="metric-card">
        <div>TOTAL POPULATION</div>
        <div class="big-font">612k</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="metric-card">
        <div>HIGH-RISK AREAS</div>
        <div class="big-font">12</div>
    </div>
    """, unsafe_allow_html=True)

# Prediction Form
st.markdown("## Poverty Rate Prediction")
st.markdown(
    "<p class='prediction-label'>Enter the following details to predict poverty rate:</p>",
    unsafe_allow_html=True
)


# Form
with st.form("prediction_form"):

    barangays = [
    "Agusan",
    "Baikingon",
    "Balubal",
    "Balulang",
    "Barangay 1",
    "Barangay 2",
    "Barangay 3",
    "Barangay 4",
    "Barangay 5",
    "Barangay 6",
    "Barangay 7",
    "Barangay 8",
    "Barangay 9",
    "Barangay 10",
    "Barangay 11",
    "Barangay 12",
    "Barangay 13",
    "Barangay 14",
    "Barangay 15",
    "Barangay 16",
    "Barangay 17",
    "Barangay 18",
    "Barangay 19",
    "Barangay 20",
    "Barangay 21",
    "Barangay 22",
    "Barangay 23",
    "Barangay 24",
    "Barangay 25",
    "Barangay 26",
    "Barangay 27",
    "Barangay 28",
    "Barangay 29",
    "Barangay 30",
    "Barangay 31",
    "Barangay 32",
    "Barangay 33",
    "Barangay 34",
    "Barangay 35",
    "Barangay 36",
    "Barangay 37",
    "Barangay 38",
    "Barangay 39",
    "Barangay 40",
    "Bayabas",
    "Bayanga",
    "Besigan",
    "Bonbon",
    "Bugo",
    "Bulua",
    "Camaman-an",
    "Canitoan",
    "Carmen",
    "Consolacion",
    "Cugman",
    "Dansolihon",
    "F.S. Catanico",
    "Gusa",
    "Indahag",
    "Kauswagan",
    "Lapasan",
    "Lumbia",
    "Macabalan",
    "Macasandig",
    "Mambuaya",
    "Nazareth",
    "Pagalungan",
    "Pagatpat",
    "Patag",
    "Pigsag-an",
    "Puerto",
    "Pueblo",
    "San Simon",
    "Tablon",
    "Taglimao",
    "Tagpangi",
    "Tignapoloan",
    "Tuburan"
]

    
    col1, col2 = st.columns(2)
    
    with col1:
        barangay = st.selectbox("Select Barangay", barangays, index=0)
        population = st.number_input(
            "Population",
            min_value=1000,
            max_value=1000000,
            value=16700,
            step=100
        )
        
    with col2:
        unemployment_rate = st.number_input(
            "Unemployment Rate (%)",
            min_value=0.0,
            max_value=100.0,
            value=7.5,
            step=0.1,
            format="%.1f"
        )
        average_income = st.number_input(
            "Average Income (PHP)",
            min_value=1000,
            max_value=100000,
            value=16500,
            step=1000
        )
    
    predict_btn = st.form_submit_button("Predict Poverty Rate")


# Prediction logic
if predict_btn and model is not None:
    try:
        features = np.array([
            float(population),
            float(average_income),
            float(unemployment_rate)
        ]).reshape(1, -1)

        predicted_value = model.predict(features)[0]
        poverty_rate = predicted_value * 100

        # Container start
        st.markdown("""
            <div style='
                padding:20px;
                border-radius:8px;
                margin-top:20px;
                box-shadow:0 4px 12px rgba(0,0,0,0.15);
                text-align:center;

        """, unsafe_allow_html=True)

        # Show Poverty Incidence
        st.markdown(
            f"""
            <p style="
                color:black;
                background:white;
                padding:15px;
                border-radius:8px;
                font-size:1.1rem;
                margin-top:10px;
                box-shadow:0 4px 10px rgba(0,0,0,0.10);
            ">
                <b>Poverty Incidence:</b> {poverty_rate:.2f} %
            </p>
            </div>
            """,
            unsafe_allow_html=True
       )

        # Determine risk level
        if poverty_rate >= 40:
            risk_text = "Highest Risk Area"
            risk_color = "red"
            risk_icon = "🔴"
        elif poverty_rate >= 25:
            risk_text = "High Risk Area"
            risk_color = "orange"
            risk_icon = "🟠"
        elif poverty_rate >= 10:
            risk_text = "Moderate Risk Area"
            risk_color = "yellow"
            risk_icon = "🟡"
        else:
            risk_text = "Low Risk Area"
            risk_color = "green"
            risk_icon = "🟢"

        # Show Risk Level
        st.markdown(
            f"""
            <p style="
                color:black;
                background:white;
                padding:15px;
                border-radius:8px;
                font-size:1.1rem;
                margin-top:10px;
                box-shadow:0 4px 10px rgba(0,0,0,0.10);
            ">
                <b>Risk Level:</b> <span style="color:{risk_color};">{risk_text} {risk_icon}</span>
</p>
            </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    except Exception as e:
        st.error(f"Error during prediction: {str(e)}")
# Add some space at the bottom
st.markdown("<br><br>", unsafe_allow_html=True)