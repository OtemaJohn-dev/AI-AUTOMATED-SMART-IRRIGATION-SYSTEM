import io
import hashlib
import json
import time
from datetime import datetime, timedelta
from pathlib import Path
import pandas as pd
import requests
import streamlit as st
from PIL import Image

try:
    import joblib
except ModuleNotFoundError:
    joblib = None

try:
    import serial
    import serial.tools.list_ports
except ModuleNotFoundError:
    serial = None

try:
    import torch
    import torch.nn as nn
    from torchvision import models, transforms
except ModuleNotFoundError:
    torch = None
    nn = None
    models = None
    transforms = None

from agent import (
    analyze_weather_for_irrigation,
    ask_crop_agent,
    get_default_thread_id,
)


st.set_page_config(page_title="AI Smart Irrigation", layout="wide")

BASE_DIR = Path(__file__).resolve().parent
HISTORY_PATH = BASE_DIR / "assistant_decisions.jsonl"
DEVICE = torch.device(
    "cuda" if torch and torch.cuda.is_available() else "cpu"
    ) if torch else None
WEATHER_CHECK_INTERVAL = timedelta(hours=6)
RAIN_LOOKAHEAD_SECONDS = 7200
AUTOMATION_TICK_SECONDS = 2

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

NORMAL_DEMO_VALUES = {
    "soil": 60,
    "temp": 25,
    "hum": 60,
}

DEMO_SCENARIOS = {
    "Normal": {
        "soil": NORMAL_DEMO_VALUES["soil"],
        "temp": NORMAL_DEMO_VALUES["temp"],
        "hum": NORMAL_DEMO_VALUES["hum"],
        "message": "Favorable crop conditions: pump is kept OFF.",
    },
    "Water Logging": {
        "soil": 88,
        "temp": 21,
        "hum": 78,
        "message": "Water logging risk: pump is kept OFF.",
    },
    "Plant Drought Stress": {
        "soil": 24,
        "temp": 33,
        "hum": 38,
        "message": "Drought stress: pump runs briefly.",
    },
    "Evapotranspiration": {
        "soil": 35,
        "temp": 36,
        "hum": 35,
        "message": "High heat and low humidity: pump runs longer.",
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
    if joblib is None:
        raise ModuleNotFoundError(
            """
            joblib is not installed.
            Install joblib to enable the irrigation model.
            """
        )
    if IRRIGATION_MODEL_PATH is None:
        raise FileNotFoundError("irrigation_model.pkl not found.")
    return joblib.load(IRRIGATION_MODEL_PATH)


@st.cache_data
def load_disease_classes():
    if DATASET_PATH is None:
        raise FileNotFoundError("dataset folder not found.")

    train_dir = DATASET_PATH / "train"
    if not train_dir.exists():
        raise FileNotFoundError(
            f"train folder not found inside dataset: {train_dir}"
        )

    classes = sorted(
        [path.name for path in train_dir.iterdir() if path.is_dir()]
    )
    if not classes:
        raise ValueError("No class folders found inside dataset/train.")
    return classes


@st.cache_resource
def load_disease_model():
    if torch is None or models is None or nn is None:
        raise ModuleNotFoundError(
            """
            torch/torchvision is not installed.
            Install them to enable disease detection.
            """
        )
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
    if transforms is None:
        raise ModuleNotFoundError(
            """
            torchvision is not installed.
            Install torchvision to enable disease detection.
            """
        )
    return transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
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
        "weather_pause_until": None,
        "agent_thread_id": get_default_thread_id(),
        "agent_history": [],
        "decision_history": [],
        "auto_refresh": True,
        "refresh_seconds": 2,
        "time_of_day": "Morning",
        "last_auto_signature": None,
        "spray_time_text": "",
        "spray_duration_seconds": 8,
        "last_spray_date": None,
        "pending_spray": None,
        "last_disease_signature": None,
        "irrigation_model_error": None,
        "disease_model_error": None,
        "demo_mode_enabled": False,
        "demo_auto_enter_disabled": False,
        "demo_last_signature": None,
        "demo_selected_name": "Normal",
        "demo_command_until": None,
        "demo_completed_reset": False,
        "demo_display_scenario": "Normal",
        "demo_display_action": "Pump OFF",
        "demo_display_command": "PUMP_OFF",
        "demo_display_reason": "Favorable crop conditions.",
        "demo_model_prediction": None,
        "demo_soil": NORMAL_DEMO_VALUES["soil"],
        "demo_temp": NORMAL_DEMO_VALUES["temp"],
        "demo_hum": NORMAL_DEMO_VALUES["hum"],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def add_history(
    event_type, decision, reason, command="", status="recorded", extra=None
):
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
    if serial is None:
        return []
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
    if serial is None:
        raise ModuleNotFoundError(
            """
            pyserial is not installed.
            Install pyserial to connect to Arduino.
            """
        )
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
                    "camera_url": data.get(
                        "camera_url"
                    ) or (
                        f"http://{camera_ip}/capture" if camera_ip else ""
                    ),
                    "camera": data.get(
                        "camera"
                    ) or (
                        f"ESP32-CAM IP: {
                            camera_ip
                        }" if camera_ip else "No camera data yet"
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
        ser.flush()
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
    if not st.session_state.connected or st.session_state.demo_mode_enabled:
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
    unknown_terms = (
        "unknown",
        "background",
        "nonplant",
        "non_plant",
        "not_plant"
    )
    is_unknown = confidence < 0.65 or any(
        term in predicted_class.lower() for term in unknown_terms
    )
    return {
        "predicted_class": predicted_class,
        "confidence": confidence,
        "is_unknown": is_unknown,
        "requires_spray": not is_unknown and "healthy" not in predicted_class.lower(),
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
    if st.session_state.last_weather_check is None:
        return True
    if st.session_state.weather_pause_until and datetime.now() >= st.session_state.weather_pause_until:
        return True
    return datetime.now() - st.session_state.last_weather_check >= WEATHER_CHECK_INTERVAL


def parse_spray_time_text(value):
    if not value or not value.strip():
        return None
    try:
        return datetime.strptime(value.strip(), "%H:%M").time()
    except (TypeError, ValueError):
        return None


def next_spray_datetime(spray_time):
    scheduled = datetime.combine(datetime.now().date(), spray_time)
    if scheduled < datetime.now():
        scheduled += timedelta(days=1)
    return scheduled


def image_signature(image):
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=85)
    return hashlib.sha256(buffer.getvalue()).hexdigest()


def run_weather_decision(force=False):
    if not st.session_state.weather_enabled or st.session_state.demo_mode_enabled:
        return
    if not force and not weather_check_due():
        return
    if st.session_state.sensor_data is None:
        return

    was_paused = st.session_state.weather_pause_until is not None

    try:
        decision = analyze_weather_for_irrigation(
            st.session_state.selected_crop,
            st.session_state.sensor_data,
        )
        action = decision.get("action", "NO_ACTION")
        pause_seconds = int(decision.get("pause_seconds", 0) or 0)
        command = ""

        if action == "PAUSE_IRRIGATION" and pause_seconds > 0:
            pause_seconds = min(max(pause_seconds, RAIN_LOOKAHEAD_SECONDS), RAIN_LOOKAHEAD_SECONDS)
            command = f"PAUSE_IRRIGATION:{pause_seconds}"
            send_raw_command(command)
            st.session_state.weather_pause_until = datetime.now() + timedelta(seconds=pause_seconds)
            st.session_state.next_weather_check = st.session_state.weather_pause_until
        elif action == "RESUME_IRRIGATION" or was_paused:
            command = "RESUME_IRRIGATION"
            send_raw_command(command)
            st.session_state.weather_pause_until = None
            st.session_state.next_weather_check = datetime.now() + WEATHER_CHECK_INTERVAL
            action = "RESUME_IRRIGATION"
        else:
            st.session_state.next_weather_check = datetime.now() + WEATHER_CHECK_INTERVAL

        st.session_state.last_weather_check = datetime.now()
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
        add_history("Weather", "Weather check failed", str(exc), status="failed")


def run_autonomous_irrigation():
    if st.session_state.demo_mode_enabled:
        return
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

    if soil >= profile["moist"]:
        signature = ("target-moisture-reached", soil, st.session_state.selected_crop)
        if st.session_state.last_auto_signature != signature:
            send_command("PUMP_OFF", "Irrigation", "Target soil moisture has been reached.")
            st.session_state.last_auto_signature = signature
        return

    if water < 10:
        signature = ("low-water", soil, water)
        if st.session_state.last_auto_signature != signature:
            send_command("PUMP_OFF", "Irrigation", "Water tank is below safe level.")
            st.session_state.last_auto_signature = signature
        return

    try:
        prediction = predict_irrigation(irrigation_model, soil, temp, hum, st.session_state.time_of_day)
    except Exception as exc:
        add_history("Irrigation", "Model error", str(exc), status="failed")
        return

    emergency = soil <= profile["critical"]
    should_irrigate = (
        (prediction == 1 or emergency)
        and soil <= profile["dry"]
        and scenario != "Water Logging"
    )
    if pause_active and not emergency:
        should_irrigate = False

    signature = (soil, round(temp, 1), round(hum, 1), scenario, prediction, pause_active, st.session_state.selected_crop)
    if st.session_state.last_auto_signature == signature:
        return

    if scenario == "Water Logging":
        send_command("PUMP_OFF", "Irrigation", "Water logging risk detected.")
    elif should_irrigate:
        seconds = min(60, max(1, int(profile["irrigation_seconds"])))
        reason = f"{scenario}; irrigation model approved watering." if not emergency else "Emergency critical soil dryness."
        send_command(f"PUMP_FOR:{seconds}", "Irrigation", reason)
    else:
        add_history(
            "Irrigation",
            "No irrigation",
            f"Scenario: {scenario}; model prediction: {prediction}; weather pause: {pause_active}.",
            status="no hardware action",
        )

    st.session_state.last_auto_signature = signature


def run_spray_for_duration(reason):
    spray_seconds = min(60, max(1, int(st.session_state.spray_duration_seconds)))
    command = f"SPRAY_FOR:{spray_seconds}"
    if send_command(command, "Disease", reason):
        st.session_state.last_spray_date = datetime.now().date()
        return True
    return False


def process_scheduled_spray():
    pending = st.session_state.get("pending_spray")
    if not pending:
        return
    scheduled_for = pending.get("scheduled_for")
    if scheduled_for is None or datetime.now() < scheduled_for:
        return

    reason = pending.get("reason", "Scheduled disease treatment.")
    if run_spray_for_duration(reason):
        add_history(
            "Disease",
            "Scheduled spray triggered",
            reason,
            status="sent",
            extra=pending,
        )
        st.session_state.pending_spray = None


def process_disease_decision(disease_result, signature):
    spray_seconds = int(st.session_state.spray_duration_seconds)
    spray_time = parse_spray_time_text(st.session_state.spray_time_text)

    if st.session_state.last_disease_signature == signature:
        return "This image has already been analysed. No duplicate spray command was sent."
    st.session_state.last_disease_signature = signature

    if disease_result.get("is_unknown"):
        send_command(
            "SPRAY_OFF",
            "Disease",
            f"Unknown image or low confidence ({disease_result['confidence'] * 100:.2f}%). No spraying.",
        )
        return "This is not confidently a plant disease image. No spraying."

    if not disease_result["requires_spray"]:
        send_command("SPRAY_OFF", "Disease", f"{disease_result['predicted_class']} detected with healthy status.")
        return "Plant looks healthy. Spray pump kept OFF."

    if spray_time is not None:
        scheduled_for = next_spray_datetime(spray_time)
        reason = (
            f"{disease_result['predicted_class']} detected. "
            f"Spray scheduled for {scheduled_for:%Y-%m-%d %H:%M}."
        )
        st.session_state.pending_spray = {
            "scheduled_for": scheduled_for,
            "duration_seconds": spray_seconds,
            "predicted_class": disease_result["predicted_class"],
            "confidence": disease_result["confidence"],
            "reason": reason,
        }
        add_history(
            "Disease",
            "Spray scheduled",
            reason,
            command=f"SPRAY_FOR:{spray_seconds}",
            status="scheduled",
            extra=st.session_state.pending_spray,
        )
        return f"Disease detected. Spray scheduled for {scheduled_for:%H:%M} for {spray_seconds} seconds."

    reason = (
        f"{disease_result['predicted_class']} detected. "
        "No spray time entered, so treatment is triggered immediately."
    )

    if run_spray_for_duration(reason):
        return f"Disease detected. Spray triggered for {spray_seconds} seconds."
    return "Disease detected, but the spray command failed. Check Arduino connection."


def decide_demo_irrigation(soil, temp, hum):
    profile = selected_profile()
    scenario = classify_rule_scenario(soil, temp, hum)
    prediction = None

    if soil >= profile["moist"]:
        return {
            "scenario": scenario,
            "prediction": prediction,
            "command": "PUMP_OFF",
            "action": "Pump OFF",
            "reason": "Target soil moisture has already been reached.",
        }

    if scenario == "Water Logging":
        return {
            "scenario": scenario,
            "prediction": prediction,
            "command": "PUMP_OFF",
            "action": "Pump OFF",
            "reason": "Water logging risk detected from crop thresholds.",
        }

    try:
        if irrigation_model is not None:
            prediction = predict_irrigation(
                irrigation_model,
                soil,
                temp,
                hum,
                st.session_state.time_of_day,
            )
    except Exception as exc:
        return {
            "scenario": scenario,
            "prediction": prediction,
            "command": "PUMP_OFF",
            "action": "Pump OFF",
            "reason": f"Irrigation model error: {exc}",
        }

    emergency = soil <= profile["critical"]
    model_approves = prediction == 1 if prediction is not None else soil <= profile["dry"]
    should_irrigate = (
        (model_approves or emergency)
        and soil <= profile["dry"]
        and scenario != "Water Logging"
    )

    if should_irrigate:
        seconds = min(60, max(1, int(profile["irrigation_seconds"])))
        reason = "Emergency critical soil dryness." if emergency else f"{scenario}; irrigation model approved watering."
        return {
            "scenario": scenario,
            "prediction": prediction,
            "command": f"PUMP_FOR:{seconds}",
            "action": "Pump ON",
            "reason": reason,
        }

    return {
        "scenario": scenario,
        "prediction": prediction,
        "command": "PUMP_OFF",
        "action": "Pump OFF",
        "reason": f"Scenario: {scenario}; model prediction: {prediction}; crop threshold says no irrigation.",
    }


def start_demo_run(decision, soil, temp, hum):
    if not st.session_state.demo_mode_enabled:
        return

    command = decision["command"]
    reason = f"{decision['reason']} Demo readings: soil={soil}, temp={temp}, humidity={hum}."
    if send_command(command, "Demonstration", reason):
        duration_seconds = 0
        if command.startswith("PUMP_FOR:"):
            duration_seconds = int(command.split(":", 1)[1])

        st.session_state.demo_command_until = (
            datetime.now() + timedelta(seconds=duration_seconds) if duration_seconds > 0 else datetime.now()
        )
        st.session_state.demo_completed_reset = False
        st.session_state.demo_display_scenario = decision["scenario"]
        st.session_state.demo_display_action = decision["action"]
        st.session_state.demo_display_command = command
        st.session_state.demo_display_reason = decision["reason"]
        st.session_state.demo_model_prediction = decision["prediction"]


def handle_demo_completion():
    if not st.session_state.demo_mode_enabled:
        return

    until = st.session_state.demo_command_until
    if until is None or st.session_state.demo_completed_reset:
        return

    if datetime.now() < until:
        return

    send_command("PUMP_OFF", "Demonstration", "Demo irrigation completed. Returning to normal figures.")
    st.session_state.demo_display_scenario = "Normal"
    st.session_state.demo_display_action = "Pump OFF"
    st.session_state.demo_display_command = "PUMP_OFF"
    st.session_state.demo_display_reason = "Demo irrigation cycle completed."
    st.session_state.demo_model_prediction = None
    st.session_state.demo_completed_reset = True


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


def live_cycle():
    process_scheduled_spray()
    if st.session_state.demo_mode_enabled:
        handle_demo_completion()
        return
    update_sensor_data()
    send_profile_if_needed()
    run_weather_decision()
    run_autonomous_irrigation()


def render_dashboard_body():
    data = st.session_state.sensor_data
    st.title("Live Autonomous Dashboard")
    if data is None:
        st.warning("Waiting for Arduino data...")
        return

    render_sensor_metrics(data)
    st.caption(f"Crop: {st.session_state.selected_crop}")
    st.caption(f"Arduino scenario: {data.get('scenario', 'Unknown')}")
    st.caption(f"Arduino local decision: {data.get('local_decision', 'Unknown')} - {data.get('local_reason', '')}")
    st.caption(f"Camera: {data.get('camera', 'No camera data yet')}")
    if data.get("camera_url"):
        st.caption(f"Camera URL: {data['camera_url']}")

    profile = selected_profile()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dry Threshold", f"{profile['dry']}%")
    c2.metric("Target Moisture", f"{profile['moist']}%")
    c3.metric("Critical Dry", f"{profile['critical']}%")
    c4.metric("Pump Duration", f"{profile['irrigation_seconds']} s")


def render_dashboard():
    require_arduino()
    if st.session_state.auto_refresh:
        @st.fragment(run_every=f"{st.session_state.refresh_seconds}s")
        def live_dashboard():
            render_dashboard_body()

        live_dashboard()
    else:
        if st.button("Refresh Now"):
            live_cycle()
        render_dashboard_body()


def render_autonomous_body():
    st.title("Autonomous Control Center")
    data = st.session_state.sensor_data
    if data is None:
        st.warning("Waiting for Arduino data...")
        return

    render_sensor_metrics(data)
    scenario = classify_rule_scenario(data["soil"], data["temp"], data["hum"])

    c1, c2, c3 = st.columns(3)
    c1.metric("Rule Scenario", scenario)
    c2.metric("Weather Pause", "ACTIVE" if data.get("pause_active", 0) == 1 else "OFF")
    c3.metric("Autonomous Mode", "ON" if st.session_state.autonomous_enabled else "OFF")

    if irrigation_model is not None and min(data["soil"], data["temp"], data["hum"]) >= 0:
        prediction = predict_irrigation(irrigation_model, data["soil"], data["temp"], data["hum"], st.session_state.time_of_day)
        st.info("Irrigation model: irrigate" if prediction == 1 else "Irrigation model: do not irrigate")

    b1, b2, b3 = st.columns(3)
    if b1.button("Force Weather Check Now"):
        run_weather_decision(force=True)
        st.rerun()
    if b2.button("Pause Irrigation 2 Hours"):
        st.session_state.weather_pause_until = datetime.now() + timedelta(seconds=RAIN_LOOKAHEAD_SECONDS)
        st.session_state.next_weather_check = st.session_state.weather_pause_until
        send_command("PAUSE_IRRIGATION:7200", "Weather", "Manual safety pause from dashboard.")
    if b3.button("Resume Irrigation"):
        st.session_state.weather_pause_until = None
        st.session_state.next_weather_check = datetime.now() + WEATHER_CHECK_INTERVAL
        send_command("RESUME_IRRIGATION", "Weather", "Manual resume from dashboard.")


def render_autonomous_control():
    require_arduino()
    if st.session_state.auto_refresh:
        @st.fragment(run_every=f"{st.session_state.refresh_seconds}s")
        def live_control():
            render_autonomous_body()

        live_control()
    else:
        if st.button("Refresh Now"):
            live_cycle()
        render_autonomous_body()


def render_crop_settings():
    st.title("Crop Profiles and Farmer Thresholds")

    crop = st.selectbox("Crop", list(CROP_PROFILES.keys()), index=list(CROP_PROFILES.keys()).index(st.session_state.selected_crop))
    if crop != st.session_state.selected_crop:
        st.session_state.selected_crop = crop
        st.session_state.custom_profile = CROP_PROFILES[crop].copy()
        st.session_state.last_profile_sent = None

    profile = st.session_state.custom_profile
    st.info(CROP_PROFILES[crop]["notes"])

    profile["critical"] = st.slider("Critical dry soil (%)", 0, 60, int(profile["critical"]))
    profile["dry"] = st.slider("Dry soil threshold (%)", profile["critical"], 80, int(profile["dry"]))
    profile["moist"] = st.slider("Target moist soil (%)", profile["dry"], 95, int(profile["moist"]))
    profile["wet"] = st.slider("Water logging threshold (%)", profile["moist"], 100, int(profile["wet"]))
    profile["irrigation_seconds"] = st.slider("Irrigation duration per cycle (seconds)", 3, 60, int(profile["irrigation_seconds"]))

    if st.button("Send Crop Profile To Arduino"):
        send_profile_if_needed(force=True)
        st.success("Crop profile sent.")


def render_treatment_control():
    st.title("AI Disease and Treatment Control")
    st.caption("Leave spray time blank for immediate treatment, or enter HH:MM to schedule treatment after disease detection.")

    if disease_model is None:
        st.warning("Disease model not loaded.")
        return

    c1, c2 = st.columns(2)
    st.session_state.spray_time_text = c1.text_input(
        "Farmer spray time (optional HH:MM)",
        value=st.session_state.spray_time_text,
        help="Example: 06:00 or 17:30. Leave blank to spray immediately.",
    )
    st.session_state.spray_duration_seconds = c2.slider(
        "Spray pump duration (seconds)",
        min_value=3,
        max_value=60,
        value=int(st.session_state.spray_duration_seconds),
    )

    parsed_spray_time = parse_spray_time_text(st.session_state.spray_time_text)
    planned_time = parsed_spray_time.strftime("%H:%M") if parsed_spray_time else "Immediate"
    st.caption(
        f"Current time: {datetime.now():%H:%M}. "
        f"Farmer spray value: {planned_time}. "
        "Disease detection follows this farmer choice."
    )
    if st.session_state.pending_spray:
        pending = st.session_state.pending_spray
        st.info(
            f"Pending spray: {pending['predicted_class']} at "
            f"{pending['scheduled_for']:%Y-%m-%d %H:%M} for "
            f"{pending['duration_seconds']} seconds."
        )

    t1, t2 = st.columns(2)
    if t1.button("Trigger Spray Now"):
        st.session_state.pending_spray = None
        run_spray_for_duration("Farmer triggered spray immediately.")
    if t2.button("Stop Spray"):
        send_command("SPRAY_OFF", "Disease", "Manual spray stop.")
        st.session_state.pending_spray = None

    default_url = st.session_state.sensor_data.get("camera_url", "") if st.session_state.sensor_data else ""
    tab1, tab2 = st.tabs(["Upload Image", "ESP32-CAM Capture"])

    def analyse_image(image):
        result = predict_disease(disease_model, image, disease_class_names)
        signature = image_signature(image)
        st.image(image, caption="Analysed crop image", use_container_width=True)
        c1, c2 = st.columns(2)
        c1.metric("Predicted Class", result["predicted_class"])
        c2.metric("Confidence", f"{result['confidence'] * 100:.2f}%")
        message = process_disease_decision(result, signature)
        if result.get("is_unknown"):
            st.warning(message)
        elif result["requires_spray"]:
            st.error(message)
        else:
            st.success(message)

    with tab1:
        uploaded = st.file_uploader("Upload affected crop image", type=["jpg", "jpeg", "png"])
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


def render_demonstration():
    require_arduino()
    st.title("System Demonstration")
    st.caption("Demo mode uses panel readings only. Selecting a case or moving sliders lets the irrigation model decide automatically.")

    if not st.session_state.demo_mode_enabled and not st.session_state.demo_auto_enter_disabled:
        st.session_state.demo_mode_enabled = True
        st.session_state.demo_last_signature = None
        st.session_state.demo_command_until = None
        st.session_state.demo_completed_reset = False
        send_command("DEMO_ON", "Demonstration", "System Demonstration page opened; panel demonstration mode enabled.")

    c1, c2 = st.columns(2)
    if c1.button("Restart Demonstration Mode"):
        st.session_state.demo_mode_enabled = True
        st.session_state.demo_auto_enter_disabled = False
        st.session_state.demo_last_signature = None
        st.session_state.demo_command_until = None
        st.session_state.demo_completed_reset = False
        send_command("DEMO_ON", "Demonstration", "Panel demonstration mode enabled.")
    if c2.button("Back To Real-Time Mode"):
        st.session_state.demo_mode_enabled = False
        st.session_state.demo_auto_enter_disabled = True
        st.session_state.demo_last_signature = None
        st.session_state.demo_command_until = None
        st.session_state.demo_completed_reset = False
        st.session_state.demo_soil = NORMAL_DEMO_VALUES["soil"]
        st.session_state.demo_temp = NORMAL_DEMO_VALUES["temp"]
        st.session_state.demo_hum = NORMAL_DEMO_VALUES["hum"]
        st.session_state.demo_display_scenario = "Normal"
        st.session_state.demo_display_action = "Pump OFF"
        st.session_state.demo_display_command = "PUMP_OFF"
        st.session_state.demo_display_reason = "Real-time sensor mode restored."
        st.session_state.demo_model_prediction = None
        send_command("DEMO_OFF", "Demonstration", "Real-time sensor mode restored.")

    st.metric("Current Mode", "DEMONSTRATION" if st.session_state.demo_mode_enabled else "REAL TIME")

    scenario_name = st.selectbox(
        "Panel Case Scenario",
        list(DEMO_SCENARIOS.keys()),
        index=list(DEMO_SCENARIOS.keys()).index(st.session_state.demo_selected_name),
    )
    defaults = DEMO_SCENARIOS[scenario_name]

    if scenario_name != st.session_state.demo_selected_name:
        st.session_state.demo_selected_name = scenario_name
        st.session_state.demo_soil = int(defaults["soil"])
        st.session_state.demo_temp = int(defaults["temp"])
        st.session_state.demo_hum = int(defaults["hum"])
        st.session_state.demo_last_signature = None
        st.session_state.demo_completed_reset = False

    soil = st.slider("Demo Soil Moisture (%)", 0, 100, key="demo_soil")
    temp = st.slider("Demo Temperature (C)", 0, 50, key="demo_temp")
    hum = st.slider("Demo Humidity (%)", 0, 100, key="demo_hum")

    decision = decide_demo_irrigation(soil, temp, hum)
    signature = (
        st.session_state.demo_mode_enabled,
        st.session_state.selected_crop,
        soil,
        temp,
        hum,
        decision["command"],
        decision["scenario"],
        decision["prediction"],
    )
    if st.session_state.demo_mode_enabled and st.session_state.demo_last_signature != signature:
        start_demo_run(decision, soil, temp, hum)
        st.session_state.demo_last_signature = signature

    if st.button("Stop Pump"):
        send_command("PUMP_OFF", "Demonstration", "Panel demonstration pump stop.")
        st.session_state.demo_command_until = datetime.now()
        st.session_state.demo_display_scenario = "Normal"
        st.session_state.demo_display_action = "Pump OFF"
        st.session_state.demo_display_command = "PUMP_OFF"
        st.session_state.demo_display_reason = "Farmer stopped the pump from the demonstration page."
        st.session_state.demo_model_prediction = None
        st.session_state.demo_completed_reset = True

    handle_demo_completion()

    display_scenario = st.session_state.demo_display_scenario if st.session_state.demo_mode_enabled else "Normal"
    display_action = st.session_state.demo_display_action if st.session_state.demo_mode_enabled else "Pump OFF"
    display_command = st.session_state.demo_display_command if st.session_state.demo_mode_enabled else "PUMP_OFF"

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Detected Scenario", display_scenario)
    m2.metric("Demo Action", display_action)
    m3.metric("Command", display_command)
    prediction = st.session_state.demo_model_prediction
    m4.metric("Model Decision", "Irrigate" if prediction == 1 else "Do Not Irrigate" if prediction == 0 else "Rule Safety")
    st.info(st.session_state.demo_display_reason)


def render_assistant_page():
    st.title("Crop Assistant")
    st.caption("The assistant answers farmer questions. Weather hardware decisions are handled by the autonomous engine.")

    for role, content in st.session_state.agent_history:
        with st.chat_message(role):
            st.markdown(content)

    prompt = st.chat_input("Ask about tomato, green pepper, sukuma wiki, broccoli, irrigation, or treatment")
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
        add_history("Assistant", "Response generated", prompt, status="answered", extra={"reply": reply})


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
    st.title("AI Automated Smart Irrigation System")

    ports = get_available_ports()
    selected_port = None
    if ports:
        selected_port = st.selectbox(
            "Arduino Port",
            ports,
            index=ports.index(st.session_state.selected_port) if st.session_state.selected_port in ports else 0,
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

    st.session_state.autonomous_enabled = st.toggle("Autonomous Control", value=st.session_state.autonomous_enabled)
    st.session_state.weather_enabled = st.toggle("Weather Check Every 6 Hours", value=st.session_state.weather_enabled)
    st.session_state.auto_refresh = st.toggle("Auto Refresh Live Data", value=st.session_state.auto_refresh)
    st.session_state.refresh_seconds = st.slider("Refresh Interval", 1, 10, st.session_state.refresh_seconds)
    st.session_state.time_of_day = st.selectbox(
        "Time of Day",
        ["Morning", "Midday", "Evening"],
        index=["Morning", "Midday", "Evening"].index(st.session_state.time_of_day),
    )

    if st.session_state.connected and not st.session_state.demo_mode_enabled:
        send_raw_command("AUTO_ON" if st.session_state.autonomous_enabled else "AUTO_OFF")

    if st.session_state.irrigation_model_error:
        st.warning(f"Irrigation model: {st.session_state.irrigation_model_error}")
    if st.session_state.disease_model_error:
        st.warning(f"Disease model: {st.session_state.disease_model_error}")
    if st.session_state.serial_error:
        st.error(st.session_state.serial_error)
    if st.session_state.next_weather_check:
        st.caption(f"Next weather check: {st.session_state.next_weather_check:%Y-%m-%d %H:%M}")

    st.caption("Latest raw serial line")
    st.code(st.session_state.last_raw_line or "No data yet")


if st.session_state.auto_refresh:
    @st.fragment(run_every=f"{AUTOMATION_TICK_SECONDS}s")
    def background_automation():
        live_cycle()

    background_automation()


@st.fragment(run_every="1s")
def scheduled_spray_tick():
    process_scheduled_spray()


scheduled_spray_tick()


pg = st.navigation(
    [
        st.Page(render_dashboard, title="Dashboard", url_path="dashboard"),
        st.Page(render_autonomous_control, title="Autonomous Control", url_path="autonomous_control"),
        st.Page(render_crop_settings, title="Crop Settings", url_path="crop_settings"),
        st.Page(render_treatment_control, title="AI Treatment Control", url_path="treatment_control"),
        st.Page(render_demonstration, title="Demonstration", url_path="demonstration"),
        st.Page(render_assistant_page, title="Crop Assistant", url_path="crop_assistant"),
        st.Page(render_history_page, title="Assistant Response History and Decisions", url_path="assistant_history"),
    ]
)

pg.run()
