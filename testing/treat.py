import io
import json
import time
from datetime import datetime, timedelta
from pathlib import Path

import joblib
import pandas as pd
import requests
import serial
import serial.tools.list_ports
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

from agent import analyze_weather_for_irrigation, ask_crop_agent, get_default_thread_id


st.set_page_config(page_title="AI Smart Irrigation", layout="wide")

BASE_DIR = Path(__file__).resolve().parent
HISTORY_PATH = BASE_DIR / "assistant_decisions.jsonl"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WEATHER_CHECK_INTERVAL = timedelta(hours=6)

DEFAULT_SPRAY_WINDOWS = [
    {"name": "Morning", "hour": 6, "minute": 0, "enabled": True},
    {"name": "Evening", "hour": 19, "minute": 0, "enabled": True},
]

CROP_PROFILES = {
    "Tomato": {
        "dry": 45,
        "moist": 65,
        "critical": 25,
        "wet": 82,
        "irrigation_seconds": 14,
        "max_temp": 30,
        "notes": "Moderate watering; avoid water logging around roots.",
    },
    "Green Pepper": {
        "dry": 50,
        "moist": 70,
        "critical": 30,
        "wet": 84,
        "irrigation_seconds": 12,
        "max_temp": 30,
        "notes": "Consistent moisture supports flowering and fruiting.",
    },
    "Sukuma Wiki": {
        "dry": 55,
        "moist": 75,
        "critical": 35,
        "wet": 86,
        "irrigation_seconds": 10,
        "max_temp": 28,
        "notes": "Leafy crop; keep soil steadily moist.",
    },
    "Broccoli": {
        "dry": 55,
        "moist": 75,
        "critical": 35,
        "wet": 85,
        "irrigation_seconds": 10,
        "max_temp": 24,
        "notes": "Prefers cool, moist soil without flooding.",
    },
}


def resolve_existing_path(candidates):
    for candidate in candidates:
        path = (BASE_DIR / candidate).resolve()
        if path.exists():
            return path
    return None


IRRIGATION_MODEL_PATH = resolve_existing_path(
    ["irrigation_model.pkl", "../irrigation_model.pkl"]
)
DISEASE_MODEL_PATH = resolve_existing_path(
    ["best_resnet_leaf_disease.pth", "../best_resnet_leaf_disease.pth"]
)
DATASET_PATH = resolve_existing_path(
    ["dataset", "data/dataset", "../dataset", "../data/dataset"]
)


@st.cache_resource
def load_irrigation_model():
    if IRRIGATION_MODEL_PATH is None:
        raise FileNotFoundError("irrigation_model.pkl not found.")
    return joblib.load(IRRIGATION_MODEL_PATH)


@st.cache_data
def load_disease_classes():
    if DATASET_PATH is None:
        raise FileNotFoundError("dataset folder not found.")

    train_dir = DATASET_PATH / "train"
    if not train_dir.exists():
        raise FileNotFoundError(f"train folder not found inside dataset: {train_dir}")

    classes = sorted([p.name for p in train_dir.iterdir() if p.is_dir()])
    if not classes:
        raise ValueError("No class folders found inside dataset/train.")

    return classes


@st.cache_resource
def load_disease_model():
    if DISEASE_MODEL_PATH is None:
        raise FileNotFoundError("best_resnet_leaf_disease.pth not found.")

    class_names = load_disease_classes()

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(class_names))

    state_dict = torch.load(DISEASE_MODEL_PATH, map_location=DEVICE)

    checkpoint_classes = state_dict["fc.weight"].shape[0]
    if checkpoint_classes != len(class_names):
        raise ValueError(
            f"Checkpoint has {checkpoint_classes} classes, "
            f"but dataset/train has {len(class_names)} classes."
        )

    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    return model


def disease_transform():
    return transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                [0.485, 0.456, 0.406],
                [0.229, 0.224, 0.225],
            ),
        ]
    )


def init_session_state():
    defaults = {
        "connected": False,
        "ser": None,
        "selected_port": None,
        "sensor_data": None,
        "last_raw_line": "",
        "serial_error": None,
        "selected_crop": "Tomato",
        "custom_profile": CROP_PROFILES["Tomato"].copy(),
        "last_profile_sent": None,
        "autonomous_enabled": True,
        "weather_enabled": True,
        "last_weather_check": None,
        "next_weather_check": None,
        "agent_thread_id": get_default_thread_id(),
        "agent_history": [],
        "decision_history": [],
        "auto_refresh": True,
        "refresh_seconds": 2,
        "time_of_day": "Morning",
        "last_auto_signature": None,
        "last_spray_window_used": None,
        "spray_windows": [window.copy() for window in DEFAULT_SPRAY_WINDOWS],
        "spray_window_minutes": 30,
        "spray_duration_seconds": 8,
        "irrigation_model_error": None,
        "disease_model_error": None,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def add_history(event_type, decision, reason, command="", status="recorded", extra=None):
    item = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "type": event_type,
        "crop": st.session_state.selected_crop,
        "decision": decision,
        "reason": reason,
        "command": command,
        "status": status,
        "sensor_data": st.session_state.get("sensor_data"),
        "extra": extra or {},
    }

    st.session_state.decision_history.insert(0, item)
    st.session_state.decision_history = st.session_state.decision_history[:200]

    try:
        with HISTORY_PATH.open("a", encoding="utf-8") as file:
            file.write(json.dumps(item, default=str) + "\n")
    except OSError:
        pass


def get_available_ports():
    return [port.device for port in serial.tools.list_ports.comports()]


def disconnect_serial():
    ser = st.session_state.get("ser")
    if ser is not None:
        try:
            ser.close()
        except Exception:
            pass

    st.session_state.ser = None
    st.session_state.connected = False
    st.session_state.selected_port = None


def connect_serial(port_name):
    disconnect_serial()

    ser = serial.Serial(port_name, 9600, timeout=1)
    time.sleep(2)
    ser.reset_input_buffer()

    st.session_state.ser = ser
    st.session_state.connected = True
    st.session_state.selected_port = port_name
    st.session_state.serial_error = None


def read_serial_data():
    ser = st.session_state.get("ser")
    latest = None

    if ser is None or not ser.is_open:
        return None

    try:
        while ser.in_waiting > 0:
            line = ser.readline().decode("utf-8", errors="ignore").strip()

            if not line:
                continue

            st.session_state.last_raw_line = line

            if not (line.startswith("{") and line.endswith("}")):
                continue

            data = json.loads(line)

            if {"soil", "temp", "hum", "water"}.issubset(data.keys()):
                camera_ip = str(data.get("camera_ip", "")).strip()

                latest = {
                    **data,
                    "camera_ip": camera_ip or "No camera IP yet",
                    "camera_url": data.get("camera_url") or (
                        f"http://{camera_ip}/capture" if camera_ip else ""
                    ),
                    "camera": data.get("camera") or (
                        f"ESP32-CAM IP: {camera_ip}" if camera_ip else "No camera data yet"
                    ),
                }

        st.session_state.serial_error = None

    except Exception as exc:
        st.session_state.serial_error = str(exc)
        disconnect_serial()

    return latest


def update_sensor_data():
    if not st.session_state.connected:
        return

    data = read_serial_data()
    if data is not None:
        st.session_state.sensor_data = data


def send_raw_command(command):
    ser = st.session_state.get("ser")

    if ser is None or not ser.is_open:
        st.session_state.serial_error = "Arduino not connected."
        return False

    try:
        ser.write(f"{command}\n".encode("utf-8"))
        st.session_state.serial_error = None
        return True

    except Exception as exc:
        st.session_state.serial_error = f"Failed to send {command}: {exc}"
        disconnect_serial()
        return False


def send_command(command, decision_type="Command", reason=""):
    ok = send_raw_command(command)

    add_history(
        decision_type,
        "Command sent" if ok else "Command failed",
        reason or command,
        command=command,
        status="sent" if ok else "failed",
    )

    return ok


def selected_profile():
    return st.session_state.custom_profile


def profile_command():
    profile = selected_profile()

    return (
        f"SET_PROFILE:{st.session_state.selected_crop},"
        f"{profile['dry']},{profile['moist']},{profile['critical']},"
        f"{profile['wet']},{profile['irrigation_seconds']}"
    )


def send_profile_if_needed(force=False):
    if not st.session_state.connected:
        return

    command = profile_command()

    if force or st.session_state.last_profile_sent != command:
        if send_raw_command(command):
            st.session_state.last_profile_sent = command

            add_history(
                "Configuration",
                "Crop profile updated",
                "Dynamic crop thresholds were sent to Arduino.",
                command=command,
                status="sent",
            )


def encode_time_of_day(time_of_day):
    return {"Morning": 0, "Midday": 1, "Evening": 2}[time_of_day]


def predict_irrigation(model, soil, temp, hum, time_of_day):
    features = pd.DataFrame(
        [
            {
                "SoilMoisture(%)": soil,
                "Temperature(C)": temp,
                "Humidity(%)": hum,
                "TimeOfDay": encode_time_of_day(time_of_day),
            }
        ]
    )

    return int(model.predict(features)[0])


def predict_disease(model, image, class_names):
    image = image.convert("RGB")
    tensor = disease_transform()(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(tensor)
        probabilities = torch.softmax(output, dim=1)[0]
        predicted_index = int(torch.argmax(probabilities).item())
        confidence = float(probabilities[predicted_index].item())

    predicted_class = class_names[predicted_index]

    return {
        "predicted_class": predicted_class,
        "confidence": confidence,
        "requires_spray": "healthy" not in predicted_class.lower(),
    }


def classify_rule_scenario(soil, temp, hum):
    profile = selected_profile()

    if soil >= profile["wet"]:
        return "Water Logging"

    if temp >= 32 and hum <= 45 and soil <= profile["dry"]:
        return "Evapotranspiration"

    if soil <= profile["dry"] and temp > profile["max_temp"] and hum < 50:
        return "Plant Drought Stress"

    return "Normal"


def weather_check_due():
    last_check = st.session_state.last_weather_check

    if last_check is None:
        return True

    return datetime.now() - last_check >= WEATHER_CHECK_INTERVAL


def run_weather_decision(force=False):
    if not st.session_state.weather_enabled:
        return

    if not force and not weather_check_due():
        return

    if st.session_state.sensor_data is None:
        return

    try:
        decision = analyze_weather_for_irrigation(
            st.session_state.selected_crop,
            st.session_state.sensor_data,
        )

        action = decision.get("action", "NO_ACTION")
        pause_seconds = int(decision.get("pause_seconds", 0) or 0)
        command = ""

        if action == "PAUSE_IRRIGATION" and pause_seconds > 0:
            command = f"PAUSE_IRRIGATION:{pause_seconds}"
            send_raw_command(command)

        elif action == "RESUME_IRRIGATION":
            command = "RESUME_IRRIGATION"
            send_raw_command(command)

        st.session_state.last_weather_check = datetime.now()
        st.session_state.next_weather_check = datetime.now() + WEATHER_CHECK_INTERVAL

        add_history(
            "Weather",
            action,
            decision.get("reason", "Weather check completed."),
            command=command,
            status="sent" if command else "no hardware action",
            extra=decision,
        )

    except Exception as exc:
        st.session_state.last_weather_check = datetime.now()
        st.session_state.next_weather_check = datetime.now() + WEATHER_CHECK_INTERVAL

        add_history(
            "Weather",
            "Weather check failed",
            str(exc),
            status="failed",
        )


def run_autonomous_irrigation():
    if not st.session_state.autonomous_enabled:
        return

    if irrigation_model is None or st.session_state.sensor_data is None:
        return

    data = st.session_state.sensor_data

    soil = int(data.get("soil", -1))
    temp = float(data.get("temp", -1))
    hum = float(data.get("hum", -1))
    water = float(data.get("water", -1))

    if min(soil, temp, hum, water) < 0:
        return

    profile = selected_profile()
    scenario = classify_rule_scenario(soil, temp, hum)
    pause_active = int(data.get("pause_active", 0)) == 1

    if water < 10:
        signature = ("low-water", soil, water)

        if st.session_state.last_auto_signature != signature:
            send_command("PUMP_OFF", "Irrigation", "Water tank is below safe level.")
            st.session_state.last_auto_signature = signature

        return

    try:
        prediction = predict_irrigation(
            irrigation_model,
            soil,
            temp,
            hum,
            st.session_state.time_of_day,
        )

    except Exception as exc:
        add_history("Irrigation", "Model error", str(exc), status="failed")
        return

    should_irrigate = prediction == 1 and scenario != "Water Logging"
    emergency = soil <= profile["critical"]

    if pause_active and not emergency:
        should_irrigate = False

    signature = (
        soil,
        round(temp, 1),
        round(hum, 1),
        scenario,
        prediction,
        pause_active,
        st.session_state.selected_crop,
    )

    if st.session_state.last_auto_signature == signature:
        return

    if scenario == "Water Logging":
        send_command("PUMP_OFF", "Irrigation", "Water logging risk detected.")

    elif should_irrigate:
        seconds = min(60, max(1, int(profile["irrigation_seconds"])))

        reason = (
            f"{scenario}; irrigation model approved watering."
            if not emergency
            else "Emergency critical soil dryness."
        )

        send_command(f"PUMP_FOR:{seconds}", "Irrigation", reason)

    else:
        add_history(
            "Irrigation",
            "No irrigation",
            f"Scenario: {scenario}; model prediction: {prediction}; weather pause: {pause_active}.",
            status="no hardware action",
        )

    st.session_state.last_auto_signature = signature


def format_spray_window(window):
    return f"{window['name']} {window['hour']:02d}:{window['minute']:02d}"


def get_enabled_spray_windows():
    return [
        window
        for window in st.session_state.spray_windows
        if window.get("enabled", True)
    ]


def get_spray_schedule_text():
    windows = get_enabled_spray_windows()

    if not windows:
        return "No active spray windows configured"

    duration = st.session_state.spray_window_minutes

    return ", ".join(
        f"{format_spray_window(window)} for {duration} min"
        for window in windows
    )


def get_current_spray_window():
    now = datetime.now()

    for window in get_enabled_spray_windows():
        start = now.replace(
            hour=int(window["hour"]),
            minute=int(window["minute"]),
            second=0,
            microsecond=0,
        )
        end = start + timedelta(minutes=st.session_state.spray_window_minutes)

        if start <= now < end:
            return format_spray_window(window)

    return None


def process_disease_decision(disease_result, spray_seconds=None):
    if spray_seconds is None:
        spray_seconds = st.session_state.spray_duration_seconds

    if not disease_result["requires_spray"]:
        send_raw_command("SPRAY_OFF")

        add_history(
            "Disease",
            "No spray",
            f"{disease_result['predicted_class']} detected with healthy status.",
            command="SPRAY_OFF",
            status="sent",
            extra=disease_result,
        )

        return "Plant looks healthy. Spray pump kept OFF."

    active_window = get_current_spray_window()

    if active_window is None:
        send_raw_command("SPRAY_OFF")
        schedule_text = get_spray_schedule_text()

        add_history(
            "Disease",
            "Spray delayed",
            f"Disease detected, but current time is outside the farmer's spray schedule: {schedule_text}.",
            command="SPRAY_OFF",
            status="sent",
            extra={**disease_result, "spray_schedule": schedule_text},
        )

        return f"Disease detected, but spray is only allowed during: {schedule_text}."

    if st.session_state.last_spray_window_used == active_window:
        add_history(
            "Disease",
            "Spray skipped",
            f"Spray for {active_window} was already triggered.",
            status="no hardware action",
            extra=disease_result,
        )

        return f"Disease detected, but spray for {active_window} was already triggered."

    command = f"SPRAY_FOR:{spray_seconds}"
    send_raw_command(command)

    st.session_state.last_spray_window_used = active_window

    add_history(
        "Disease",
        "Spray triggered",
        f"{disease_result['predicted_class']} detected.",
        command=command,
        status="sent",
        extra=disease_result,
    )

    return f"Disease detected. Spray triggered for {spray_seconds} seconds."


def require_arduino():
    if not st.session_state.connected:
        st.warning("Connect the Arduino from the sidebar to use this page.")
        st.stop()


def render_sensor_metrics(data):
    c1, c2, c3, c4, c5, c6 = st.columns(6)

    c1.metric("Soil Moisture", f"{data.get('soil', -1)}%")
    c2.metric("Temperature", f"{data.get('temp', -1)} C")
    c3.metric("Humidity", f"{data.get('hum', -1)}%")
    c4.metric("Water Level", f"{data.get('water', -1)} cm")
    c5.metric("Pump", "ON" if data.get("pump", 0) == 1 else "OFF")
    c6.metric("Spray", "ON" if data.get("spray", 0) == 1 else "OFF")


def render_dashboard():
    require_arduino()

    update_sensor_data()
    send_profile_if_needed()
    run_weather_decision()
    run_autonomous_irrigation()

    st.title("Live Autonomous Dashboard")

    data = st.session_state.sensor_data

    if data is None:
        st.warning("Waiting for Arduino data...")
        return

    render_sensor_metrics(data)

    st.caption(f"Crop: {st.session_state.selected_crop}")
    st.caption(f"Arduino scenario: {data.get('scenario', 'Unknown')}")
    st.caption(
        f"Arduino local decision: {data.get('local_decision', 'Unknown')} - "
        f"{data.get('local_reason', '')}"
    )
    st.caption(f"Camera: {data.get('camera', 'No camera data yet')}")

    if data.get("camera_url"):
        st.caption(f"Camera URL: {data['camera_url']}")

    profile = selected_profile()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Dry Threshold", f"{profile['dry']}%")
    c2.metric("Target Moisture", f"{profile['moist']}%")
    c3.metric("Critical Dry", f"{profile['critical']}%")
    c4.metric("Pump Duration", f"{profile['irrigation_seconds']} s")


def render_autonomous_control():
    require_arduino()

    update_sensor_data()
    send_profile_if_needed()
    run_weather_decision()
    run_autonomous_irrigation()

    st.title("Autonomous Control Center")

    data = st.session_state.sensor_data

    if data is None:
        st.warning("Waiting for Arduino data...")
        return

    render_sensor_metrics(data)

    scenario = classify_rule_scenario(data["soil"], data["temp"], data["hum"])

    st.subheader("Decision Layers")

    c1, c2, c3 = st.columns(3)

    c1.metric("Rule Scenario", scenario)
    c2.metric("Weather Pause", "ACTIVE" if data.get("pause_active", 0) == 1 else "OFF")
    c3.metric("Autonomous Mode", "ON" if st.session_state.autonomous_enabled else "OFF")

    if irrigation_model is not None and min(data["soil"], data["temp"], data["hum"]) >= 0:
        prediction = predict_irrigation(
            irrigation_model,
            data["soil"],
            data["temp"],
            data["hum"],
            st.session_state.time_of_day,
        )

        st.info(
            "Irrigation model: irrigate"
            if prediction == 1
            else "Irrigation model: do not irrigate"
        )

    b1, b2, b3 = st.columns(3)

    if b1.button("Force Weather Check Now"):
        run_weather_decision(force=True)
        st.rerun()

    if b2.button("Pause Irrigation 2 Hours"):
        send_command(
            "PAUSE_IRRIGATION:7200",
            "Weather",
            "Manual safety pause from dashboard.",
        )

    if b3.button("Resume Irrigation"):
        send_command(
            "RESUME_IRRIGATION",
            "Weather",
            "Manual resume from dashboard.",
        )


def render_crop_settings():
    st.title("Crop Profiles and Farmer Thresholds")

    crop = st.selectbox(
        "Crop",
        list(CROP_PROFILES.keys()),
        index=list(CROP_PROFILES.keys()).index(st.session_state.selected_crop),
    )

    if crop != st.session_state.selected_crop:
        st.session_state.selected_crop = crop
        st.session_state.custom_profile = CROP_PROFILES[crop].copy()
        st.session_state.last_profile_sent = None

    profile = st.session_state.custom_profile

    st.info(CROP_PROFILES[crop]["notes"])

    profile["critical"] = st.slider(
        "Critical dry soil (%)",
        0,
        60,
        int(profile["critical"]),
    )

    profile["dry"] = st.slider(
        "Dry soil threshold (%)",
        profile["critical"],
        80,
        int(profile["dry"]),
    )

    profile["moist"] = st.slider(
        "Target moist soil (%)",
        profile["dry"],
        95,
        int(profile["moist"]),
    )

    profile["wet"] = st.slider(
        "Water logging threshold (%)",
        profile["moist"],
        100,
        int(profile["wet"]),
    )

    profile["irrigation_seconds"] = st.slider(
        "Irrigation duration per cycle (seconds)",
        3,
        60,
        int(profile["irrigation_seconds"]),
    )

    if st.button("Send Crop Profile To Arduino"):
        send_profile_if_needed(force=True)
        st.success("Crop profile sent.")


def render_treatment_control():
    st.title("AI Disease and Treatment Control")
    st.caption("Disease AI runs only when an image is uploaded or captured.")

    if disease_model is None:
        st.warning("Disease model not loaded.")
        return

    with st.expander("Farmer Spray Schedule", expanded=True):
        st.session_state.spray_window_minutes = st.slider(
            "Spray active window length (minutes)",
            min_value=5,
            max_value=120,
            value=int(st.session_state.spray_window_minutes),
            step=5,
            help=(
                "If the time is set to 6:00 and this is 30 minutes, "
                "spraying is allowed from 6:00 to 6:30."
            ),
        )

        st.session_state.spray_duration_seconds = st.slider(
            "Spray pump duration when disease is detected (seconds)",
            min_value=3,
            max_value=60,
            value=int(st.session_state.spray_duration_seconds),
        )

        for index, window in enumerate(st.session_state.spray_windows):
            c1, c2, c3, c4 = st.columns([1, 2, 2, 2])

            window["enabled"] = c1.checkbox(
                "On",
                value=bool(window.get("enabled", True)),
                key=f"spray_window_enabled_{index}",
            )

            window["name"] = c2.text_input(
                "Name",
                value=window.get("name", f"Window {index + 1}"),
                key=f"spray_window_name_{index}",
            )

            window["hour"] = c3.number_input(
                "Hour",
                min_value=0,
                max_value=23,
                value=int(window.get("hour", 6)),
                key=f"spray_window_hour_{index}",
            )

            window["minute"] = c4.number_input(
                "Minute",
                min_value=0,
                max_value=59,
                value=int(window.get("minute", 0)),
                key=f"spray_window_minute_{index}",
            )

        b1, b2, b3 = st.columns(3)

        if b1.button("Add Spray Time"):
            st.session_state.spray_windows.append(
                {
                    "name": f"Window {len(st.session_state.spray_windows) + 1}",
                    "hour": 12,
                    "minute": 0,
                    "enabled": True,
                }
            )
            st.rerun()

        if b2.button("Remove Last Spray Time") and len(st.session_state.spray_windows) > 1:
            st.session_state.spray_windows.pop()
            st.session_state.last_spray_window_used = None
            st.rerun()

        if b3.button("Reset Spray Times"):
            st.session_state.spray_windows = [
                window.copy() for window in DEFAULT_SPRAY_WINDOWS
            ]
            st.session_state.spray_window_minutes = 30
            st.session_state.spray_duration_seconds = 8
            st.session_state.last_spray_window_used = None
            st.rerun()

        st.info(f"Current allowed spray schedule: {get_spray_schedule_text()}")

    default_url = (
        st.session_state.sensor_data.get("camera_url", "")
        if st.session_state.sensor_data
        else ""
    )

    tab1, tab2 = st.tabs(["Upload Image", "ESP32-CAM Capture"])

    def analyse_image(image):
        result = predict_disease(disease_model, image, disease_class_names)

        st.image(image, caption="Analysed crop image", use_container_width=True)

        c1, c2 = st.columns(2)

        c1.metric("Predicted Class", result["predicted_class"])
        c2.metric("Confidence", f"{result['confidence'] * 100:.2f}%")

        message = process_disease_decision(result)

        if result["requires_spray"]:
            st.error(message)
        else:
            st.success(message)

    with tab1:
        uploaded = st.file_uploader(
            "Upload affected crop image",
            type=["jpg", "jpeg", "png"],
        )

        if uploaded is not None:
            analyse_image(Image.open(uploaded))

    with tab2:
        camera_url = st.text_input("ESP32-CAM capture URL", value=default_url)

        if st.button("Capture And Analyse"):
            try:
                response = requests.get(camera_url, timeout=10)
                response.raise_for_status()

                analyse_image(Image.open(io.BytesIO(response.content)))

            except Exception as exc:
                st.error(f"Camera capture failed: {exc}")


def render_assistant_page():
    st.title("Crop Assistant")
    st.caption(
        "The assistant answers farmer questions. Weather hardware decisions "
        "are handled by the autonomous engine."
    )

    for role, content in st.session_state.agent_history:
        with st.chat_message(role):
            st.markdown(content)

    prompt = st.chat_input(
        "Ask about tomato, green pepper, sukuma wiki, broccoli, irrigation, or treatment"
    )

    if prompt:
        st.session_state.agent_history.append(("user", prompt))

        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    reply = ask_crop_agent(prompt, st.session_state.agent_thread_id)
                except Exception as exc:
                    reply = f"Assistant error: {exc}"

                st.markdown(reply)

        st.session_state.agent_history.append(("assistant", reply))

        add_history(
            "Assistant",
            "Response generated",
            prompt,
            status="answered",
            extra={"reply": reply},
        )


def render_history_page():
    st.title("Assistant Response History and Decisions")

    if st.session_state.agent_history:
        st.subheader("Assistant Responses")

        for role, content in st.session_state.agent_history[-20:]:
            st.markdown(f"**{role.title()}**: {content}")

    st.subheader("Autonomous Decisions")

    if not st.session_state.decision_history:
        st.info("No decisions recorded yet.")
        return

    table = pd.DataFrame(st.session_state.decision_history)

    st.dataframe(
        table[["time", "type", "crop", "decision", "command", "status", "reason"]],
        use_container_width=True,
        hide_index=True,
    )

    with st.expander("Full decision details"):
        st.json(st.session_state.decision_history)


def render_demonstration():
    require_arduino()

    st.title("System Demonstration")
    st.caption(
        "Show how one controller adapts to tomatoes, green pepper, "
        "sukuma wiki, and broccoli."
    )

    crop = st.selectbox("Demo Crop", list(CROP_PROFILES.keys()), key="demo_crop")
    profile = CROP_PROFILES[crop]

    soil = st.slider("Demo Soil Moisture (%)", 0, 100, profile["dry"])
    temp = st.slider("Demo Temperature (C)", 0, 50, profile["max_temp"] + 2)
    hum = st.slider("Demo Humidity (%)", 0, 100, 50)

    old_crop = st.session_state.selected_crop
    old_profile = st.session_state.custom_profile

    st.session_state.selected_crop = crop
    st.session_state.custom_profile = profile.copy()

    scenario = classify_rule_scenario(soil, temp, hum)

    st.session_state.selected_crop = old_crop
    st.session_state.custom_profile = old_profile

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Scenario", scenario)
    c2.metric("Dry Threshold", f"{profile['dry']}%")
    c3.metric("Target Moisture", f"{profile['moist']}%")
    c4.metric("Pump Time", f"{profile['irrigation_seconds']} s")

    if st.button("Apply This Demo Crop Profile"):
        st.session_state.selected_crop = crop
        st.session_state.custom_profile = profile.copy()

        send_profile_if_needed(force=True)

        st.success(f"{crop} profile applied to Arduino.")


init_session_state()

try:
    irrigation_model = load_irrigation_model()
except Exception as exc:
    irrigation_model = None
    st.session_state.irrigation_model_error = str(exc)

try:
    disease_class_names = load_disease_classes()
    disease_model = load_disease_model()
except Exception as exc:
    disease_model = None
    disease_class_names = []
    st.session_state.disease_model_error = str(exc)


with st.sidebar:
    st.title("AI Smart Irrigation")

    ports = get_available_ports()
    selected_port = None

    if ports:
        selected_port = st.selectbox(
            "Arduino Port",
            ports,
            index=ports.index(st.session_state.selected_port)
            if st.session_state.selected_port in ports
            else 0,
        )
    else:
        st.info("No serial ports detected.")

    c1, c2 = st.columns(2)

    if c1.button("Connect"):
        if selected_port is None:
            st.error("No Arduino port available.")
        else:
            try:
                connect_serial(selected_port)
                st.success(f"Connected to {selected_port}")
            except Exception as exc:
                disconnect_serial()
                st.error(f"Connection failed: {exc}")

    if c2.button("Disconnect"):
        disconnect_serial()
        st.info("Disconnected.")

    st.session_state.autonomous_enabled = st.toggle(
        "Autonomous Control",
        value=st.session_state.autonomous_enabled,
    )

    st.session_state.weather_enabled = st.toggle(
        "Weather Check Every 6 Hours",
        value=st.session_state.weather_enabled,
    )

    st.session_state.auto_refresh = st.toggle(
        "Auto Refresh Live Data",
        value=st.session_state.auto_refresh,
    )

    st.session_state.refresh_seconds = st.slider(
        "Refresh Interval",
        1,
        10,
        st.session_state.refresh_seconds,
    )

    st.session_state.time_of_day = st.selectbox(
        "Time of Day",
        ["Morning", "Midday", "Evening"],
        index=["Morning", "Midday", "Evening"].index(st.session_state.time_of_day),
    )

    if st.session_state.connected:
        send_raw_command("AUTO_ON" if st.session_state.autonomous_enabled else "AUTO_OFF")

    if st.session_state.irrigation_model_error:
        st.warning(f"Irrigation model: {st.session_state.irrigation_model_error}")

    if st.session_state.disease_model_error:
        st.warning(f"Disease model: {st.session_state.disease_model_error}")

    if st.session_state.serial_error:
        st.error(st.session_state.serial_error)

    if st.session_state.next_weather_check:
        st.caption(
            f"Next weather check: {st.session_state.next_weather_check:%Y-%m-%d %H:%M}"
        )

    st.caption("Latest raw serial line")
    st.code(st.session_state.last_raw_line or "No data yet")


if st.session_state.auto_refresh:

    @st.fragment(run_every=f"{st.session_state.refresh_seconds}s")
    def background_tick():
        update_sensor_data()
        send_profile_if_needed()
        run_weather_decision()
        run_autonomous_irrigation()

    background_tick()


# pg = st.navigation(
#     [
#         st.Page(render_dashboard, title="Dashboard"),
#         st.Page(render_autonomous_control, title="Autonomous Control"),
#         st.Page(render_crop_settings, title="Crop Settings"),
#         st.Page(render_treatment_control, title="AI Treatment Control"),
#         st.Page(render_demonstration, title="Demonstration"),
#         st.Page(render_assistant_page, title="Crop Assistant"),
#         st.Page(
#             render_history_page,
#             title="Assistant Response History and Decisions",
#         ),
#     ]
# )

# pg.run()


pg = st.navigation(
    [
        st.Page(render_dashboard, title="Dashboard", url_path="dashboard"),
        st.Page(render_autonomous_control, title="Autonomous Control", url_path="autonomous_control"),
        st.Page(render_crop_settings, title="Crop Settings", url_path="crop_settings"),
        st.Page(render_treatment_control, title="AI Treatment Control", url_path="treatment_control"),
        st.Page(render_demonstration, title="Demonstration", url_path="demonstration"),
        st.Page(render_assistant_page, title="Crop Assistant", url_path="crop_assistant"),
        st.Page(
            render_history_page,
            title="Assistant Response History and Decisions",
            url_path="assistant_history",
        ),
    ]
)

pg.run()
