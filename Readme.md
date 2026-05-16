# AI Automated Smart Irrigation System

## Project Overview

The AI Automated Smart Irrigation System is an intelligent farming solution designed to improve irrigation efficiency, reduce water wastage, and support healthier crop production. The system uses sensors, Arduino-based hardware control, artificial intelligence, weather awareness, and crop disease detection to automate irrigation and treatment decisions.

The system monitors soil moisture, temperature, humidity, water level, and crop condition in real time. Based on this data, it decides whether to irrigate, stop irrigation, pause watering due to expected rainfall, or trigger crop treatment when disease is detected.

## Sustainable Development Goals

This project mainly supports **SDG 2: Zero Hunger** by improving agricultural productivity and crop health. It also contributes to:

- **SDG 6: Clean Water and Sanitation** through efficient water use.
- **SDG 9: Industry, Innovation and Infrastructure** through smart agricultural technology.
- **SDG 12: Responsible Consumption and Production** by reducing water and chemical wastage.
- **SDG 13: Climate Action** through weather-aware irrigation decisions.

## System Architecture

![System Architecture](images/system_architecture.png)

### 1. Data Collection Section

The data collection section contains the sensors used to monitor the farm environment. These sensors collect real-time values from the field and send them to the Arduino kit.

The sensors include:

- Soil moisture sensor
- DHT11 temperature and humidity sensor
- Ultrasonic water level sensor
- ESP32-CAM or uploaded crop image for crop disease detection

This section provides the raw data needed by the system to understand the condition of the soil, environment, water tank, and crop.

### 2. Arduino Kit

The Arduino kit acts as the main hardware controller. It receives data from the sensors, sends the collected data to the AI model and web application, and receives back commands for controlling the pump and spray system.

The Arduino is responsible for:

- Reading sensor values
- Sending sensor data to the web application
- Receiving irrigation and spray commands
- Controlling the pump relay
- Controlling the spray relay
- Protecting the system from unsafe actions, such as pumping when water is low

In this project, the Arduino connects the software intelligence to the real hardware.

### 3. AI Model

The AI model is the intelligence part of the system. It receives data from the Arduino and analyzes it to make decisions.

The project uses two main AI models:

- **Random Forest Classifier** for irrigation prediction
- **ResNet-18 Convolutional Neural Network** for crop disease detection

The irrigation model uses soil moisture, temperature, humidity, and time of day to decide whether the crop needs water. The disease detection model analyzes crop images to determine whether the plant is healthy or diseased.

The AI model then sends feedback and decisions to the Arduino and the web application.

### 4. Web Application

The web application is built using Streamlit. It provides a dashboard where the farmer or user can monitor the system and interact with it.

The web application displays:

- Live soil moisture
- Temperature
- Humidity
- Water level
- Pump status
- Spray status
- Crop profile
- AI decisions
- Weather decisions
- Disease detection results
- System history

The web application also allows the farmer to select crop profiles, trigger disease analysis, test the spray pump, view decision history, and demonstrate different crop scenarios.

### 5. Irrigation Section

The irrigation section contains the water tank and irrigation pump. When the system decides that the crop needs water, the Arduino activates the pump relay and water is supplied to the crop.

The irrigation section is controlled by:

- Soil moisture level
- Crop dry threshold
- Target moisture threshold
- Water tank level
- AI irrigation prediction
- Weather condition

If the soil reaches the target moisture level, the pump is stopped automatically to prevent water wastage and water logging.

### 6. Crop Treatment Section

The crop treatment section contains the chemical tank and spray pump. When the disease detection model identifies a diseased crop, the system sends a spray command to the Arduino.

The Arduino then activates the spray relay for the selected spray duration. If the crop is healthy, the spray pump remains off.

This section helps the farmer respond quickly to crop disease and reduce delayed treatment.


<!-- The system architecture is composed of three main layers:

1. **Sensing Layer**

   This layer collects real-time field data using sensors and camera input.

   - Soil moisture sensor
   - DHT11 temperature and humidity sensor
   - Ultrasonic water level sensor
   - ESP32-CAM or uploaded crop image

2. **Processing and Intelligence Layer**

   This layer analyzes sensor data and crop images to make intelligent decisions.

   - Arduino microcontroller reads sensor data.
   - Streamlit dashboard displays live values.
   - Random Forest model predicts irrigation need.
   - ResNet-18 model detects crop disease.
   - AI weather agent checks rainfall conditions.
   - Decision history stores actions and reasons.

3. **Actuation Layer**

   This layer performs physical actions based on system decisions.

   - Pump relay controls irrigation.
   - Spray relay controls treatment.
   - Arduino receives commands from the Streamlit application. -->

## System Flow

The system begins by collecting field data from sensors and crop images from the camera. The Arduino reads the sensor values and sends them to the Streamlit application through serial communication. The Streamlit dashboard displays the live readings and uses AI models, weather analysis, and crop thresholds to make decisions.

If the soil moisture is below the dry threshold, the system may trigger irrigation. If the target moisture level is reached, the pump is stopped automatically to prevent water wastage and water logging. If rain is expected within the next two hours, the AI weather agent pauses irrigation. If no rain is expected, irrigation is resumed automatically.

For treatment, the crop image is analyzed by the disease detection model. If the plant is healthy, the spray remains off. If disease is detected, the system sends a spray command to the Arduino, and the spray relay is activated for the selected duration.

<!-- ```text
Sensors and Camera
        ↓
Arduino Microcontroller
        ↓
Serial Communication
        ↓
Streamlit Dashboard and AI Models
        ↓
Decision Making
        ↓
Command Sent Back to Arduino
        ↓
Pump Relay / Spray Relay Activated or Stopped
        ↓
Decision Recorded in History
``` -->

## Data and Feedback Flow

The system has two important flows:

### Data Collection Flow

```text
Sensors -> Arduino Kit -> AI Model -> Web Application
```

The sensors collect farm data. The Arduino receives this data and sends it to the AI model and web application for analysis and display.

### Feedback and Control Flow

```text
AI Model -> Arduino Kit -> Irrigation Section / Crop Treatment Section
```

After analysis, the AI model sends feedback to the Arduino. The Arduino uses this feedback to switch the pump or spray relay ON or OFF.

## Main Features

- Real-time soil moisture, temperature, humidity, and water level monitoring.
- Automatic irrigation based on crop-specific thresholds.
- Pump stops automatically when target soil moisture is reached.
- Weather-aware irrigation pause and resume.
- AI-based crop disease detection using images.
- Automatic spray treatment when disease is detected.
- Farmer-friendly Streamlit dashboard.
- Crop profile configuration for Tomato, Green Pepper, Sukuma Wiki, and Broccoli.
- Demonstration mode for presenting water logging, drought stress, and evapotranspiration scenarios.
- Response history for all decisions and hardware commands.

## Machine Learning Models Used

### Irrigation Prediction Model

The irrigation model uses a **Random Forest Classifier**. It predicts whether irrigation is required using the following inputs:

- Soil moisture
- Temperature
- Humidity
- Time of day

The output is:

- `Water`
- `No Water`

### Disease Detection Model

The crop disease detection model uses **ResNet-18**, a Convolutional Neural Network architecture. Transfer learning is used by starting from a pre-trained ResNet-18 model and adapting it to classify crop leaf disease images.

The input is:

- Crop leaf image

The output is:

- Healthy crop class
- Disease crop class

## Hardware Components

- Arduino UNO
- Soil moisture sensor
- DHT11 temperature and humidity sensor
- HC-SR04 ultrasonic sensor
- Pump relay module
- Spray relay module
- Water pump (Peristalic pump)
- Spray pump (Submersible pump)
- ESP32-CAM
- External power supply
- Jumper wires and breadboard

## Software Tools and Libraries

- Python
- Streamlit
- Pandas
- Joblib
- Scikit-learn
- PyTorch
- Torchvision
- Pillow
- Requests
- PySerial
- Arduino IDE

## How to Run the System

1. Upload the Arduino code to the Arduino UNO using Arduino IDE.

2. Connect the sensors, pump relay, spray relay, and ESP32-CAM according to the pin configuration in the Arduino code.

3. Install the required Python libraries:

```bash
pip install streamlit pandas joblib scikit-learn torch torchvision pillow requests pyserial
```

4. Run the Streamlit application:

```bash
streamlit run ./final.py
```

5. Open the dashboard in the browser and connect to the correct Arduino serial port.

## Arduino Pin Connections

```text
Soil moisture AO - A0
DHT11 DATA       - D7
HC-SR04 TRIG     - D11
HC-SR04 ECHO     - D10
Pump relay IN    - D8
Spray relay IN   - D13
ESP32-CAM TX     - Arduino D2 RX
ESP32-CAM RX     - Arduino D3 TX
ESP32-CAM GND    - Arduino GND
```

## Expected System Behavior

- If soil moisture is below the dry threshold, the pump can turn on.
- If soil moisture reaches the target moisture level, the pump turns off.
- If water level is too low, the pump remains off.
- If water logging is detected, irrigation is stopped.
- If rain is expected within two hours, irrigation is paused.
- If disease is detected from a crop image, the spray pump runs for the selected duration.
- All decisions are recorded in the history page.

## Methodology

This project follows the prototype methodology. An initial working prototype was developed, tested, evaluated, and improved based on observed system behavior and user feedback. This approach was suitable because the project combines software, sensors, AI models, relays, and real-time hardware control.

The system was improved through repeated testing of irrigation control, disease detection, spray treatment, weather decisions, relay behavior, and demonstration mode.

## Conclusion

The AI Automated Smart Irrigation System provides a smart, sustainable, and farmer-friendly approach to irrigation and crop treatment. By combining real-time monitoring, artificial intelligence, weather awareness, and automation, the system helps reduce water wastage, improve crop health, and support more efficient agricultural production.