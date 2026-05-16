#include <DHT.h>
#include <SoftwareSerial.h>

SoftwareSerial espSerial(2, 3);

#define DHTPIN 7
#define DHTTYPE DHT11
DHT dht(DHTPIN, DHTTYPE);

const byte soilPin = A0;
const byte trigPin = 11;
const byte echoPin = 10;
const byte relayPin = 8;
const byte sprayRelayPin = 13;

const bool PUMP_RELAY_ACTIVE_LOW = false;
const bool SPRAY_RELAY_ACTIVE_LOW = true;

const float tempOffset = 28;
const float humOffset = 35;
const float tankHeight = 25.0;
const float lowWaterThreshold = 10.0;

byte criticalDrySoil = 20;
byte drySoil = 35;
byte moistSoil = 60;
byte wetSoil = 80;
byte autoIrrigationSeconds = 12;

const unsigned long maxAutoPumpRunMs = 20000UL;
const unsigned long wateringCooldownMs = 60000UL;

unsigned long lastAutoWaterAt = 0;
unsigned long irrigationPausedUntil = 0;
unsigned long manualPumpUntil = 0;
unsigned long manualSprayUntil = 0;
unsigned long lastPublishAt = 0;

bool pumpState = false;
bool sprayState = false;
bool demoMode = false;
bool autonomousEnabled = true;

float waterLevel = -1;
float prevSoil = 50;

int lastSoil = -1;
float lastTemp = -1;
float lastHum = -1;

char commandBuffer[96];
byte commandIndex = 0;

char espPacket[32];
byte espIndex = 0;
bool capturing = false;

char cameraIP[16] = "";
char cropName[18] = "Tomato";

enum ScenarioCode {
  SC_NORMAL,
  SC_WATER_LOGGING,
  SC_EVAP,
  SC_DROUGHT
};

enum DecisionCode {
  DC_WAIT,
  DC_WATER,
  DC_STOP,
  DC_CONFIG,
  DC_AUTO,
  DC_RESUME,
  DC_PAUSE
};

enum ReasonCode {
  RS_START,
  RS_OK,
  RS_AUTO_OFF,
  RS_DEMO,
  RS_LOW_WATER,
  RS_WEATHER_PAUSE,
  RS_COOLDOWN,
  RS_WET,
  RS_CRITICAL_DRY,
  RS_WATER_LOGGING,
  RS_EVAP,
  RS_DROUGHT,
  RS_DRY,
  RS_CONFIG,
  RS_AUTO_ON,
  RS_AUTO_DISABLED,
  RS_RESUME,
  RS_PAUSE
};

ScenarioCode scenarioCode = SC_NORMAL;
DecisionCode decisionCode = DC_WAIT;
ReasonCode reasonCode = RS_START;

void setPump(bool on) {
  digitalWrite(relayPin, on ? (PUMP_RELAY_ACTIVE_LOW ? LOW : HIGH) : (PUMP_RELAY_ACTIVE_LOW ? HIGH : LOW));
  pumpState = on;
}

void setSpray(bool on) {
  digitalWrite(sprayRelayPin, on ? (SPRAY_RELAY_ACTIVE_LOW ? LOW : HIGH) : (SPRAY_RELAY_ACTIVE_LOW ? HIGH : LOW));
  sprayState = on;
}

bool waterAvailable() {
  return waterLevel >= lowWaterThreshold;
}

bool canRunPumpSafely() {
  return !demoMode && waterAvailable();
}

bool canUseDHT(float temp, float hum) {
  return temp >= 0 && hum >= 0;
}

bool irrigationPauseActive() {
  return irrigationPausedUntil > 0 && millis() < irrigationPausedUntil;
}

bool pumpCooldownFinished() {
  return lastAutoWaterAt == 0 || millis() - lastAutoWaterAt >= wateringCooldownMs;
}

bool manualSprayActive() {
  return manualSprayUntil > 0 && millis() < manualSprayUntil;
}

bool startsWith(const char *text, const char *prefix) {
  return strncmp(text, prefix, strlen(prefix)) == 0;
}

const __FlashStringHelper *scenarioText() {
  switch (scenarioCode) {
    case SC_WATER_LOGGING: return F("Water Logging");
    case SC_EVAP: return F("Evapotranspiration");
    case SC_DROUGHT: return F("Plant Drought Stress");
    default: return F("Normal");
  }
}

const __FlashStringHelper *decisionText() {
  switch (decisionCode) {
    case DC_WATER: return F("WATER");
    case DC_STOP: return F("STOP");
    case DC_CONFIG: return F("CONFIG");
    case DC_AUTO: return F("AUTO");
    case DC_RESUME: return F("RESUME");
    case DC_PAUSE: return F("PAUSE");
    default: return F("WAIT");
  }
}

const __FlashStringHelper *reasonText() {
  switch (reasonCode) {
    case RS_OK: return F("Soil moisture is acceptable");
    case RS_AUTO_OFF: return F("Autonomous control is disabled");
    case RS_DEMO: return F("Demo mode is active");
    case RS_LOW_WATER: return F("Water level is low or unknown");
    case RS_WEATHER_PAUSE: return F("Weather pause is active");
    case RS_COOLDOWN: return F("Watering cooldown is active");
    case RS_WET: return F("Soil is already very wet");
    case RS_CRITICAL_DRY: return F("Critical soil dryness");
    case RS_WATER_LOGGING: return F("Water logging risk detected");
    case RS_EVAP: return F("Hot and dry conditions are increasing water loss");
    case RS_DROUGHT: return F("Plant drought stress detected");
    case RS_DRY: return F("Soil moisture is below dry threshold");
    case RS_CONFIG: return F("Crop profile updated from dashboard");
    case RS_AUTO_ON: return F("Autonomous mode enabled");
    case RS_AUTO_DISABLED: return F("Autonomous mode disabled");
    case RS_RESUME: return F("Weather pause cleared by AI controller");
    case RS_PAUSE: return F("Irrigation paused by weather-aware AI controller");
    default: return F("Starting");
  }
}

bool looksLikeIPAddress(const char *text) {
  byte dots = 0;
  byte digits = 0;

  for (byte i = 0; text[i] != '\0'; i++) {
    char c = text[i];

    if (c == '.') {
      dots++;
    } else if (isDigit(c)) {
      digits++;
    } else {
      return false;
    }
  }

  return dots == 3 && digits >= 4;
}

void updateCameraIP(const char *newIP) {
  if (!looksLikeIPAddress(newIP)) {
    return;
  }

  if (strcmp(cameraIP, newIP) == 0) {
    return;
  }

  strncpy(cameraIP, newIP, sizeof(cameraIP) - 1);
  cameraIP[sizeof(cameraIP) - 1] = '\0';

  Serial.print(F("ESP32 IP: "));
  Serial.println(cameraIP);
}

void parseCameraPacket(char *packet) {
  char *ipStart = packet;

  if (startsWith(packet, "<IP:")) {
    ipStart = packet + 4;
    char *end = strchr(ipStart, '>');
    if (end != NULL) {
      *end = '\0';
    }
  } else if (startsWith(packet, "IP:")) {
    ipStart = packet + 3;
  }

  updateCameraIP(ipStart);
}

char *csvPart(char *text, byte index) {
  byte found = 0;
  char *token = strtok(text, ",");

  while (token != NULL) {
    if (found == index) {
      return token;
    }

    found++;
    token = strtok(NULL, ",");
  }

  return NULL;
}

void applyCropProfile(char *payload) {
  char working[80];

  strncpy(working, payload, sizeof(working) - 1);
  working[sizeof(working) - 1] = '\0';

  char *crop = csvPart(working, 0);
  if (crop != NULL && strlen(crop) > 0) {
    strncpy(cropName, crop, sizeof(cropName) - 1);
    cropName[sizeof(cropName) - 1] = '\0';
  }

  strncpy(working, payload, sizeof(working) - 1);
  working[sizeof(working) - 1] = '\0';

  int newDry = 0;
  int newMoist = 0;
  int newCritical = 0;
  int newWet = 0;
  int newSeconds = 0;

  char *token = strtok(working, ",");
  byte part = 0;

  while (token != NULL) {
    if (part == 1) newDry = atoi(token);
    if (part == 2) newMoist = atoi(token);
    if (part == 3) newCritical = atoi(token);
    if (part == 4) newWet = atoi(token);
    if (part == 5) newSeconds = atoi(token);

    part++;
    token = strtok(NULL, ",");
  }

  if (newCritical >= 0 && newCritical <= 100) criticalDrySoil = newCritical;
  if (newDry > criticalDrySoil && newDry <= 100) drySoil = newDry;
  if (newMoist >= drySoil && newMoist <= 100) moistSoil = newMoist;
  if (newWet >= moistSoil && newWet <= 100) wetSoil = newWet;
  if (newSeconds > 0 && newSeconds <= 60) autoIrrigationSeconds = newSeconds;

  decisionCode = DC_CONFIG;
  reasonCode = RS_CONFIG;
}

void stopPumpIfUnsafe() {
  if (pumpState && !waterAvailable()) {
    setPump(false);
    manualPumpUntil = 0;
    decisionCode = DC_STOP;
    reasonCode = RS_LOW_WATER;
  }
}

void stopPumpAtTargetMoisture(int soilPercent) {
  if (!pumpState || demoMode) {
    return;
  }

  if (soilPercent >= moistSoil) {
    setPump(false);
    manualPumpUntil = 0;
    decisionCode = DC_STOP;
    reasonCode = RS_OK;
  }
}

void setup() {
  Serial.begin(9600);
  espSerial.begin(9600);
  dht.begin();

  pinMode(trigPin, OUTPUT);
  pinMode(echoPin, INPUT);
  pinMode(relayPin, OUTPUT);
  pinMode(sprayRelayPin, OUTPUT);

  setPump(false);
  setSpray(false);

  Serial.println(F("SMART IRRIGATION SYSTEM READY"));
  Serial.println(F("Waiting for ESP32-CAM IP..."));
}

void handleCommand(char *cmd) {
  if (strlen(cmd) == 0) {
    return;
  }

  if (strcmp(cmd, "PUMP_ON") == 0) {
    if (waterAvailable() || demoMode) {
      setPump(true);
      manualPumpUntil = 0;
    }
  } else if (strcmp(cmd, "PUMP_OFF") == 0) {
    setPump(false);
    manualPumpUntil = 0;
  } else if (strcmp(cmd, "SPRAY_ON") == 0) {
    setSpray(true);
    manualSprayUntil = 0;
  } else if (strcmp(cmd, "SPRAY_OFF") == 0) {
    setSpray(false);
    manualSprayUntil = 0;
  } else if (strcmp(cmd, "DEMO_ON") == 0) {
    demoMode = true;
    setPump(false);
    setSpray(false);
    manualPumpUntil = 0;
    manualSprayUntil = 0;
  } else if (strcmp(cmd, "DEMO_OFF") == 0) {
    demoMode = false;
    setPump(false);
    setSpray(false);
    manualPumpUntil = 0;
    manualSprayUntil = 0;
  } else if (strcmp(cmd, "AUTO_ON") == 0) {
    autonomousEnabled = true;
    decisionCode = DC_AUTO;
    reasonCode = RS_AUTO_ON;
  } else if (strcmp(cmd, "AUTO_OFF") == 0) {
    autonomousEnabled = false;
    setPump(false);
    decisionCode = DC_AUTO;
    reasonCode = RS_AUTO_DISABLED;
  } else if (strcmp(cmd, "RESUME_IRRIGATION") == 0) {
    irrigationPausedUntil = 0;
    decisionCode = DC_RESUME;
    reasonCode = RS_RESUME;
  } else if (startsWith(cmd, "PAUSE_IRRIGATION:")) {
    int seconds = atoi(cmd + 17);
    if (seconds <= 0) seconds = 3600;

    setPump(false);
    irrigationPausedUntil = millis() + ((unsigned long)seconds * 1000UL);
    decisionCode = DC_PAUSE;
    reasonCode = RS_PAUSE;
  } else if (startsWith(cmd, "SET_PROFILE:")) {
    applyCropProfile(cmd + 12);
  } else if (startsWith(cmd, "PUMP_FOR:")) {
    int seconds = atoi(cmd + 9);

    if (seconds > 0 && (waterAvailable() || demoMode)) {
      setPump(true);
      manualPumpUntil = millis() + ((unsigned long)seconds * 1000UL);
    }
  } else if (startsWith(cmd, "SPRAY_FOR:")) {
    int seconds = atoi(cmd + 10);

    if (seconds > 0) {
      setSpray(true);
      manualSprayUntil = millis() + ((unsigned long)seconds * 1000UL);
    }
  }
}

void readSerialCommands() {
  while (Serial.available()) {
    char c = (char)Serial.read();

    if (c == '\n') {
      commandBuffer[commandIndex] = '\0';
      handleCommand(commandBuffer);
      commandIndex = 0;
    } else if (c != '\r' && commandIndex < sizeof(commandBuffer) - 1) {
      commandBuffer[commandIndex++] = c;
    }
  }
}

void processManualTimers() {
  unsigned long now = millis();

  if (manualPumpUntil > 0 && now >= manualPumpUntil) {
    setPump(false);
    manualPumpUntil = 0;
  }

  if (manualSprayUntil > 0 && now >= manualSprayUntil) {
    setSpray(false);
    manualSprayUntil = 0;
  }
}

void readESP32Messages() {
  while (espSerial.available()) {
    char c = (char)espSerial.read();

    if (c == '<') {
      capturing = true;
      espIndex = 0;
    }

    if (capturing && espIndex < sizeof(espPacket) - 1) {
      espPacket[espIndex++] = c;
    }

    if (c == '>') {
      capturing = false;
      espPacket[espIndex] = '\0';
      parseCameraPacket(espPacket);
      espIndex = 0;
    }
  }
}

void checkWaterLevel() {
  digitalWrite(trigPin, LOW);
  delayMicroseconds(2);

  digitalWrite(trigPin, HIGH);
  delayMicroseconds(10);

  digitalWrite(trigPin, LOW);

  long duration = pulseIn(echoPin, HIGH, 30000);

  if (duration == 0) {
    waterLevel = -1;
    return;
  }

  float distance = duration * 0.034 / 2.0;
  waterLevel = tankHeight - distance;

  if (waterLevel < 0) waterLevel = 0;
  if (waterLevel > tankHeight) waterLevel = tankHeight;
}

int getSoilMoisture() {
  int total = 0;

  for (byte i = 0; i < 10; i++) {
    total += analogRead(soilPin);
    delay(20);
  }

  int avg = total / 10;
  int soilPercent = map(avg, 1023, 0, 0, 100);

  return constrain(soilPercent, 0, 100);
}

bool getDHT(float &temp, float &hum) {
  float h = dht.readHumidity();
  float t = dht.readTemperature();

  if (isnan(h) || isnan(t)) {
    return false;
  }

  temp = constrain(t + tempOffset, 0, 50);
  hum = constrain(h + humOffset, 0, 100);

  return true;
}

float waterlogStress(float soil, float previousSoil, float hum, float temp) {
  float score = 0;

  if (soil > 80) score += 3 * (soil - 80);
  if (soil >= previousSoil) score += 2;
  if (hum > 85) score += (hum - 85);
  if (temp < 20) score += (20 - temp);

  return score;
}

ScenarioCode classifyScenario(float soil, float temp, float hum) {
  if (soil >= wetSoil) return SC_WATER_LOGGING;
  if (temp >= 32 && hum <= 45 && soil <= drySoil) return SC_EVAP;
  if (soil < drySoil && temp > 30 && hum < 50) return SC_DROUGHT;

  return SC_NORMAL;
}

bool shouldWaterLocally(int soil, float temp, float hum) {
  decisionCode = DC_WAIT;
  reasonCode = RS_OK;

  if (!autonomousEnabled) {
    reasonCode = RS_AUTO_OFF;
    return false;
  }

  if (demoMode) {
    reasonCode = RS_DEMO;
    return false;
  }

  if (!waterAvailable()) {
    reasonCode = RS_LOW_WATER;
    return false;
  }

  if (irrigationPauseActive() && soil > criticalDrySoil) {
    reasonCode = RS_WEATHER_PAUSE;
    return false;
  }

  if (!pumpCooldownFinished()) {
    reasonCode = RS_COOLDOWN;
    return false;
  }

  if (soil >= moistSoil) {
    reasonCode = RS_OK;
    return false;
  }

  if (soil >= wetSoil) {
    reasonCode = RS_WET;
    return false;
  }

  if (soil <= criticalDrySoil) {
    decisionCode = DC_WATER;
    reasonCode = RS_CRITICAL_DRY;
    return true;
  }

  if (canUseDHT(temp, hum)) {
    scenarioCode = classifyScenario(soil, temp, hum);

    if (scenarioCode == SC_WATER_LOGGING) {
      reasonCode = RS_WATER_LOGGING;
      return false;
    }

    if (scenarioCode == SC_EVAP) {
      decisionCode = DC_WATER;
      reasonCode = RS_EVAP;
      return true;
    }

    if (scenarioCode == SC_DROUGHT) {
      decisionCode = DC_WATER;
      reasonCode = RS_DROUGHT;
      return true;
    }
  }

  if (soil <= drySoil) {
    decisionCode = DC_WATER;
    reasonCode = RS_DRY;
    return true;
  }

  return false;
}

void updateSprayDecision(int soil, float temp, float hum) {
  if (demoMode || !autonomousEnabled || !canUseDHT(temp, hum)) {
    return;
  }

  if (manualSprayActive()) {
    return;
  }

  if (temp >= 32 && hum <= 45 && soil < wetSoil && waterAvailable()) {
    setSpray(true);
  } else if (temp < 30 || hum > 55 || soil >= wetSoil) {
    setSpray(false);
  }
}

void waterPlant() {
  if (!canRunPumpSafely()) {
    setPump(false);
    return;
  }

  setPump(true);

  unsigned long startTime = millis();
  unsigned long allowedRunMs = (unsigned long)autoIrrigationSeconds * 1000UL;

  if (allowedRunMs > maxAutoPumpRunMs) {
    allowedRunMs = maxAutoPumpRunMs;
  }

  while (millis() - startTime < allowedRunMs) {
    readSerialCommands();
    readESP32Messages();
    processManualTimers();
    checkWaterLevel();

    if (!canRunPumpSafely()) break;

    int soilPercent = getSoilMoisture();
    if (soilPercent >= moistSoil) break;

    delay(1000);
  }

  setPump(false);
  lastAutoWaterAt = millis();
}

void printCameraUrl() {
  if (cameraIP[0] == '\0') {
    return;
  }

  Serial.print(F("http://"));
  Serial.print(cameraIP);
  Serial.print(F("/capture"));
}

void sendToUI(int soil, float temp, float hum, float water) {
  Serial.print(F("{\"soil\":"));
  Serial.print(soil);

  Serial.print(F(",\"temp\":"));
  Serial.print(temp, 1);

  Serial.print(F(",\"hum\":"));
  Serial.print(hum, 1);

  Serial.print(F(",\"water\":"));
  Serial.print(water, 1);

  Serial.print(F(",\"pump\":"));
  Serial.print(pumpState ? 1 : 0);

  Serial.print(F(",\"spray\":"));
  Serial.print(sprayState ? 1 : 0);

  Serial.print(F(",\"demo_mode\":"));
  Serial.print(demoMode ? 1 : 0);

  Serial.print(F(",\"autonomous\":"));
  Serial.print(autonomousEnabled ? 1 : 0);

  Serial.print(F(",\"pause_active\":"));
  Serial.print(irrigationPauseActive() ? 1 : 0);

  Serial.print(F(",\"dry_threshold\":"));
  Serial.print(drySoil);

  Serial.print(F(",\"moist_threshold\":"));
  Serial.print(moistSoil);

  Serial.print(F(",\"critical_threshold\":"));
  Serial.print(criticalDrySoil);

  Serial.print(F(",\"wet_threshold\":"));
  Serial.print(wetSoil);

  Serial.print(F(",\"irrigation_seconds\":"));
  Serial.print(autoIrrigationSeconds);

  Serial.print(F(",\"camera\":\""));
  if (cameraIP[0] == '\0') {
    Serial.print(F("Waiting..."));
  } else {
    Serial.print(F("ESP32-CAM IP: "));
    Serial.print(cameraIP);
  }

  Serial.print(F("\",\"camera_ip\":\""));
  Serial.print(cameraIP);

  Serial.print(F("\",\"camera_url\":\""));
  printCameraUrl();

  Serial.print(F("\",\"crop\":\""));
  Serial.print(cropName);

  Serial.print(F("\",\"scenario\":\""));
  Serial.print(scenarioText());

  Serial.print(F("\",\"local_decision\":\""));
  Serial.print(decisionText());

  Serial.print(F("\",\"local_reason\":\""));
  Serial.print(reasonText());

  Serial.println(F("\"}"));
}

void loop() {
  readSerialCommands();
  readESP32Messages();
  processManualTimers();
  checkWaterLevel();
  stopPumpIfUnsafe();

  int soil = getSoilMoisture();
  stopPumpAtTargetMoisture(soil);

  float temp = -1;
  float hum = -1;

  if (!getDHT(temp, hum)) {
    temp = -1;
    hum = -1;
  }

  lastSoil = soil;
  lastTemp = temp;
  lastHum = hum;

  if (!demoMode) {
    if (canUseDHT(temp, hum)) {
      float sWaterlog = waterlogStress(soil, prevSoil, hum, temp);
      scenarioCode = classifyScenario(soil, temp, hum);

      if (scenarioCode == SC_WATER_LOGGING || sWaterlog > 50) {
        setPump(false);
        decisionCode = DC_WAIT;
        reasonCode = RS_WATER_LOGGING;
      } else if (shouldWaterLocally(soil, temp, hum) && !pumpState) {
        waterPlant();
      }

      updateSprayDecision(soil, temp, hum);
      prevSoil = soil;
    } else {
      scenarioCode = SC_NORMAL;

      if (shouldWaterLocally(soil, temp, hum) && !pumpState) {
        waterPlant();
      }
    }
  } else {
    scenarioCode = SC_NORMAL;
    decisionCode = DC_WAIT;
    reasonCode = RS_DEMO;
  }

  if (millis() - lastPublishAt >= 2000) {
    sendToUI(lastSoil, lastTemp, lastHum, waterLevel);
    lastPublishAt = millis();
  }
}
