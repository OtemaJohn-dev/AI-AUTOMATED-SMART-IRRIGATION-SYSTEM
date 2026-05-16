import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
from PIL import Image
import os

# LOAD MODEL
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
model_path = os.path.join(BASE_DIR, "irrigation_model.pkl")
model = joblib.load(model_path)

# PAGE CONFIG
st.set_page_config(
    page_title="AI Automated Smart Irrigation System",
    layout="wide"
)

# SIDEBAR
st.sidebar.title("🍅 AI Automated Smart Irrigation System")

# Access pages
page = st.sidebar.selectbox(
    "📂 Select Page",
    [
        "Dashboard",
        "Live Camera",
        "Irrigation Control",
        "Crop Treatment",
        "Sensor Analytics",
        "System Alerts",
        "Tomato Care Guide"
    ]
)

# SENSOR INPUTS
st.sidebar.subheader("🌱 Sensor Inputs")

soil_moisture = st.sidebar.slider("Soil Moisture (%)", 0, 100, 50)
temperature = st.sidebar.slider("Temperature (°C)", 0, 50, 28)
humidity = st.sidebar.slider("Humidity (%)", 0, 100, 60)
time_of_day = st.sidebar.selectbox("Time", ["Morning", "Midday", "Evening"])

time_map = {"Morning": 1, "Midday": 2, "Evening": 3}

# AI PREDICTION 
input_data = pd.DataFrame([{
    'SoilMoisture(%)': soil_moisture,
    'Temperature(C)': temperature,
    'Humidity(%)': humidity,
    'TimeOfDay': time_map[time_of_day]
}])

prediction = model.predict(input_data)[0]
decision = "WATER" if prediction == 1 else "NO WATER"

# DASHBOARD
if page == "Dashboard":

    st.title("📊 AI Automated Smart Irrigation system Dashboard")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Soil Moisture", f"{soil_moisture}%")
    col2.metric("Temperature", f"{temperature}°C")
    col3.metric("Humidity", f"{humidity}%")
    col4.metric("AI Decision", decision)

    st.subheader("System Status")

    if decision == "WATER":
        st.success("Irrigation Required")
    else:
        st.info("No Irrigation Needed")

# CAMERA
elif page == "Live Camera":

    st.title("📷 Tomato Monitoring System (Treatment section)")

    option = st.selectbox(
        "Select Mode",
        ["Live Camera Feed", "Upload Image"]
    )

    # 🔴 LIVE CAMERA
    if option == "Live Camera Feed":
        st.subheader("ESP32-CAM Live Feed")

        camera_url = st.text_input(
            "Enter Camera Stream URL",
            "http://192.168.4.1:81/stream"
        )

        st.image(camera_url)
        st.info("Live monitoring active")

    # 🔵 IMAGE UPLOAD
    else:
        st.subheader("Upload Tomato Image")

        uploaded_file = st.file_uploader(
            "Upload Image",
            type=["jpg", "png", "jpeg"]
        )

        if uploaded_file:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image")

            st.success("Image sent to AI model")
            st.warning("Prediction: Diseased Leaf and tomato fruit (Replace with real model)")

# IRRIGATION CONTROL
elif page == "Irrigation Control":

    st.title("💧 AI Automated Smart Irrigation System")

    mode = st.selectbox("Mode", ["Automatic", "Manual"])

    if mode == "Automatic":
        st.info("AI Controlled Irrigation")
        st.write("Decision:", decision)

    else:
        col1, col2 = st.columns(2)

        if col1.button("Start Pump"):
            st.success("Pump ON")

        if col2.button("Stop Pump"):
            st.error("Pump OFF")

# TREATMENT 
elif page == "Crop Treatment":

    st.title("🧪 Treatment System")

    treatment = st.selectbox(
        "Select Treatment",
        ["Pesticide", "Fertilizer", "Fungicide"]
    )

    if st.button("Apply Treatment"):
        st.success(f"{treatment} Applied")

# ANALYTICS
elif page == "Sensor Analytics":

    st.title("📈 Sensor Trends")

    df = pd.DataFrame({
        "Soil Moisture": [soil_moisture]*10,
        "Temperature": [temperature]*10,
        "Humidity": [humidity]*10
    })

    st.line_chart(df)

# ALERTS
elif page == "System Alerts":

    st.title("🚨 Alerts")

    if soil_moisture < 30:
        st.error("Soil too dry")

    if humidity > 85:
        st.warning("High humidity - disease risk")

    if decision == "WATER":
        st.warning("Irrigation required")

    st.success("System monitoring active")

# GUIDE
elif page == "Tomato Care Guide":

    st.title("🍅 Updates on Tomato Care Guide and weather conditions")

    st.write("""
    🌡 Temperature: 21–29°C  
    💧 Soil Moisture: 40–70%  
    🌫 Humidity: 60–80%  
    """)

    st.subheader("Farmer Tips")

    st.write("""
    • Water early morning  
    • Avoid overwatering  
    • Monitor humidity levels  
    • Use fungicides in high humidity  
    • Ensure proper sunlight  
    """)