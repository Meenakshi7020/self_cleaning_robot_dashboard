import streamlit as st
import joblib
import numpy as np
from datetime import datetime

# Load model and scaler
model = joblib.load("self_cleaning_robot_model.pkl")
scaler = joblib.load("scaler.pkl")

# Page setup
st.set_page_config(
    page_title="🤖 Self-Cleaning Robot Dashboard",
    page_icon="🤖",
    layout="wide",
)

# ================= CUSTOM STYLES =================
st.markdown("""
    <style>
    /* --- Sidebar Styling --- */
    [data-testid="stSidebar"] {
        background-color: #0f172a; /* Dark Navy Sidebar */
        color: #ffffff !important;
    }
    [data-testid="stSidebar"] h1, 
    [data-testid="stSidebar"] h2, 
    [data-testid="stSidebar"] h3, 
    [data-testid="stSidebar"] p, 
    [data-testid="stSidebar"] span, 
    [data-testid="stSidebar"] label {
        color: #ffffff !important;
        font-weight: 600;
    }
    div[role='radiogroup'] label, div[role='checkbox'] label {
        color: #ffffff !important;
    }
    [data-testid="stSidebar"] hr {
        border-color: #334155 !important;
    }

    /* --- Main Dashboard Background --- */
    .stApp {
        background-color: #0b0f19;
        color: white;
    }

    /* --- Buttons --- */
    .stButton>button {
        background-color: #22c55e;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 20px;
        font-weight: 600;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background-color: #16a34a;
    }

    /* --- Titles --- */
    h1, h2, h3, h4 {
        color: #38bdf8 !important; /* Cyan Blue headings */
    }

    /* --- Info boxes --- */
    .stInfo {
        background-color: #1e293b !important;
        color: #e2e8f0 !important;
    }
    </style>
""", unsafe_allow_html=True)

# ================= SIDEBAR =================
# Replace dog with a robot image
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/4712/4712100.png", width=110)
st.sidebar.markdown("<h2 style='color:white;'>🤖 Control Panel</h2>", unsafe_allow_html=True)

page = st.sidebar.radio(
    "Navigate",
    ["🏠 Main Dashboard", "📊 Analytics", "ℹ️ About"]
)

st.sidebar.markdown("<hr>", unsafe_allow_html=True)
st.sidebar.subheader("⚙️ Settings")
show_prob = st.sidebar.checkbox("Show Prediction Probabilities", True)

# ================= MAIN DASHBOARD =================
if page == "🏠 Main Dashboard":
    st.title("🧹 Self-Cleaning Robot Dashboard")
    st.markdown("### AI-Powered Obstacle Detection & Floor Cleaning Robot")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### ⏰ Current Time")
        st.info(datetime.now().strftime("%H:%M:%S"))
    with col2:
        st.markdown("#### 📅 Date")
        st.info(datetime.now().strftime("%A, %B %d, %Y"))

    st.markdown("---")
    st.subheader("⚙️ Robot Sensor Inputs")

    col1, col2, col3 = st.columns(3)
    with col1:
        Ultrasonic_Distance_cm = st.slider("Ultrasonic Distance (cm)", 0, 200, 50)
        Floor_Dust_Level = st.slider("Floor Dust Level (%)", 0, 100, 40)
    with col2:
        Battery_Level = st.slider("Battery Level (%)", 0, 100, 80)
        Motor_Left_Speed = st.slider("Left Motor Speed", 0, 500, 250)
    with col3:
        Motor_Right_Speed = st.slider("Right Motor Speed", 0, 500, 250)
        Mopping_Motor = st.selectbox("Mopping Motor (0=OFF, 1=ON)", [0, 1])
        Obstacle_Detected = st.selectbox("Obstacle Detected (0=No, 1=Yes)", [0, 1])

    input_data = np.array([[Ultrasonic_Distance_cm,
                            Floor_Dust_Level,
                            Battery_Level,
                            Obstacle_Detected,
                            Motor_Left_Speed,
                            Motor_Right_Speed,
                            Mopping_Motor]])

    input_scaled = scaler.transform(input_data)

    st.markdown("---")
    if st.button("🚀 Predict Robot Action"):
        prediction = model.predict(input_scaled)
        st.success(f"🤖 Predicted Robot Action: **{prediction[0]}**")

        if show_prob:
            try:
                probs = model.predict_proba(input_scaled)[0]
                st.info(f"Prediction Confidence: {max(probs)*100:.2f}%")
            except:
                st.warning("Prediction probabilities unavailable for this model.")

# ================= ANALYTICS PAGE =================
elif page == "📊 Analytics":
    st.title("📊 Robot Performance Analytics")
    st.markdown("Visualizations for robot performance, cleaning coverage, and motor behavior coming soon!")

# ================= ABOUT PAGE =================
elif page == "ℹ️ About":
    st.title("ℹ️ About Project")
    st.markdown("""
        **Project:** Self-Cleaning Robot  
        **Team:** Robotics & AI Group  
        **Tech Stack:** Arduino, Ultrasonic Sensor, Python, Streamlit, Machine Learning  
        **Description:**  
        This robot autonomously detects obstacles, manages motor control, and cleans surfaces using an AI model.
    """)
