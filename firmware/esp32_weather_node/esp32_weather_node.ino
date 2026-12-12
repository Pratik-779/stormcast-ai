#include <WiFi.h>
#include <Wire.h>
#include <PubSubClient.h>
#include <Adafruit_BMP280.h>
#include <SparkFun_AS3935.h>
#include <ArduinoJson.h>

// --------------------------- User configuration ---------------------------
constexpr char WIFI_SSID[] = "YOUR_WIFI_SSID";
constexpr char WIFI_PASSWORD[] = "YOUR_WIFI_PASSWORD";
// Set this to the Wi-Fi IPv4 address printed by launch_system.py.
constexpr char MQTT_SERVER[] = "YOUR_LAPTOP_IPV4";
constexpr uint16_t MQTT_PORT = 1883;
constexpr char MQTT_TOPIC[] = "weather/esp32/telemetry";

constexpr int I2C_SDA_PIN = 21;
constexpr int I2C_SCL_PIN = 22;
constexpr int AS3935_IRQ_PIN = 4;
constexpr uint8_t AS3935_I2C_ADDRESS = 0x03;
constexpr uint32_t PUBLISH_INTERVAL_MS = 5000;
constexpr uint32_t WIFI_RETRY_INTERVAL_MS = 10000;
constexpr uint32_t MQTT_RETRY_INTERVAL_MS = 5000;
constexpr uint32_t STRIKE_HOLD_MS = 30000;
constexpr uint32_t BMP_WARNING_INTERVAL_MS = 10000;
// No AS3935 fitted? Publish labeled calm values so the demo keeps running.
// Every packet carries lightning_simulated=true, so the dashboard never
// presents these values as live lightning-sensor measurements.
constexpr bool SIMULATE_AS3935_WHEN_ABSENT = true;

Adafruit_BMP280 bmp;  // Global Wire bus shared with AS3935.
SparkFun_AS3935 lightning(AS3935_I2C_ADDRESS);
WiFiClient wifiClient;
PubSubClient mqtt(wifiClient);

bool hasBMP280 = false;
bool hasAS3935 = false;
bool bmpFaultActive = false;
volatile bool lightningIrqPending = false;

uint32_t lastPublishMs = 0;
uint32_t lastWiFiAttemptMs = 0;
uint32_t lastMQTTAttemptMs = 0;
uint32_t lastBmpWarningMs = 0;
uint32_t lastStrikeMs = 0;
float lastStrikeDistanceKm = -1.0f;
uint32_t lastStrikeEnergy = 0;
bool wifiWasConnected = false;

// I2C, Serial, JSON, and MQTT are unsafe inside an ISR: only set a flag here.
void IRAM_ATTR onLightningInterrupt() {
  lightningIrqPending = true;
}

void useBMP280Fallback(float &temperatureC, float &pressureHpa) {
  temperatureC = 28.0f;
  pressureHpa = 1013.25f;
}

// Calm, distant-lightning values for demos without a physical AS3935.
// Mostly "no strike"; occasionally a far-away storm cell (25-40 km).
void readSimulatedLightning(float &distanceKm, uint32_t &energy) {
  if ((esp_random() % 100) < 75) {
    distanceKm = -1.0f;  // No strike detected.
    energy = 0;
    return;
  }
  distanceKm = 25.0f + float(esp_random() % 150) / 10.0f;  // 25.0-39.9 km.
  energy = 20 + esp_random() % 380;
}

void readEnvironment(float &temperatureC, float &pressureHpa) {
  if (!hasBMP280) {
    useBMP280Fallback(temperatureC, pressureHpa);
    return;
  }

  temperatureC = bmp.readTemperature();
  pressureHpa = bmp.readPressure() / 100.0F;  // Adafruit returns pascals.
  const bool valid = !isnan(temperatureC) && !isnan(pressureHpa) &&
                     pressureHpa >= 300.0f && pressureHpa <= 1100.0f &&
                     temperatureC >= -40.0f && temperatureC <= 85.0f;
  if (!valid) {
    // Never block MQTT/AS3935 because a breadboard wire has loosened.
    useBMP280Fallback(temperatureC, pressureHpa);
    const uint32_t now = millis();
    if (!bmpFaultActive || now - lastBmpWarningMs >= BMP_WARNING_INTERVAL_MS) {
      Serial.println("WARNING: BMP280 I2C/read failure; using 28.0 C and 1013.25 hPa fallback.");
      lastBmpWarningMs = now;
    }
    bmpFaultActive = true;
    return;
  }

  if (bmpFaultActive) {
    Serial.println("BMP280 recovered; live temperature/pressure restored.");
    bmpFaultActive = false;
  }
}

void publishTelemetry() {
  if (!mqtt.connected()) return;

  float temperatureC, pressureHpa;
  readEnvironment(temperatureC, pressureHpa);

  // Idle packets use -1/0. A validated strike remains visible for 30 seconds.
  float distanceKm = -1.0f;
  uint32_t energy = 0;
  bool lightningSimulated = false;
  if (!hasAS3935 && SIMULATE_AS3935_WHEN_ABSENT) {
    readSimulatedLightning(distanceKm, energy);
    lightningSimulated = true;
  } else if (lastStrikeMs != 0 && millis() - lastStrikeMs <= STRIKE_HOLD_MS) {
    distanceKm = lastStrikeDistanceKm;
    energy = lastStrikeEnergy;
  }

  StaticJsonDocument<256> document;
  document["temperature"] = serialized(String(temperatureC, 2));
  document["pressure"] = serialized(String(pressureHpa, 2));
  document["lightning_distance_km"] = distanceKm;
  document["lightning_energy"] = energy;
  document["lightning_simulated"] = lightningSimulated;

  char payload[256];
  const size_t length = serializeJson(document, payload, sizeof(payload));
  if (mqtt.publish(MQTT_TOPIC, reinterpret_cast<const uint8_t *>(payload), length, false)) {
    if (lightningSimulated) {
      Serial.printf("MQTT PUBLISH (AS3935 SIMULATED): %s\n", payload);
    } else {
      Serial.printf("MQTT PUBLISH: %s\n", payload);
    }
  } else {
    Serial.println("WARNING: MQTT publish failed; reconnect logic remains active.");
  }
}

void handleLightningInterrupt() {
  if (!hasAS3935) {
    lightningIrqPending = false;
    return;
  }
  // Reading this register identifies lightning, noise, and disturbers.
  const uint8_t interruptSource = lightning.readInterruptReg();
  if (interruptSource == NOISE_TO_HIGH) {
    Serial.println("AS3935: noise floor too high; not classified as lightning.");
    return;
  }
  if (interruptSource == DISTURBER_DETECT) {
    Serial.println("AS3935: disturber rejected; not classified as lightning.");
    return;
  }
  if (interruptSource != LIGHTNING) return;

  const uint8_t measuredDistance = lightning.distanceToStorm();
  lastStrikeDistanceKm = (measuredDistance == 63) ? -1.0f : float(measuredDistance);
  lastStrikeEnergy = lightning.lightningEnergy();
  lastStrikeMs = millis();
  Serial.printf("AS3935 LIGHTNING: distance=%.1f km, raw energy=%lu\n",
                lastStrikeDistanceKm, static_cast<unsigned long>(lastStrikeEnergy));
  publishTelemetry();  // Immediate validated-lightning publication.
}

void manageWiFiAndMQTT() {
  const uint32_t now = millis();

  // WiFi.begin() is asynchronous here: no retry while-loop and no delay().
  if (WiFi.status() != WL_CONNECTED) {
    if (wifiWasConnected) {
      Serial.println("Wi-Fi disconnected; sensor processing continues.");
      wifiWasConnected = false;
    }
    if (now - lastWiFiAttemptMs >= WIFI_RETRY_INTERVAL_MS) {
      lastWiFiAttemptMs = now;
      Serial.println("Wi-Fi reconnect attempt started (non-blocking).");
      WiFi.mode(WIFI_STA);
      WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
    }
    return;
  }

  if (!wifiWasConnected) {
    wifiWasConnected = true;
    Serial.print("Wi-Fi ONLINE, ESP32 IP: ");
    Serial.println(WiFi.localIP());
    // Force an environmental publish after the first successful MQTT connect.
    lastPublishMs = now - PUBLISH_INTERVAL_MS;
  }

  if (!mqtt.connected() && now - lastMQTTAttemptMs >= MQTT_RETRY_INTERVAL_MS) {
    lastMQTTAttemptMs = now;
    String clientId = "esp32-weather-" + String((uint32_t)ESP.getEfuseMac(), HEX);
    Serial.printf("MQTT connection attempt: %s:%u\n", MQTT_SERVER, MQTT_PORT);
    if (mqtt.connect(clientId.c_str())) {
      Serial.println("MQTT ONLINE: weather/esp32/telemetry publishing enabled.");
      lastPublishMs = now - PUBLISH_INTERVAL_MS;
    } else {
      Serial.printf("MQTT offline (state=%d); retry without blocking sensors.\n", mqtt.state());
    }
  }
}

void setup() {
  Serial.begin(115200);
  delay(300);
  Serial.println("\nBOOT: ESP32 BMP280 + AS3935 weather node");

  Wire.begin(I2C_SDA_PIN, I2C_SCL_PIN);
  Wire.setClock(100000);
  Wire.setTimeOut(50);  // Bound failed I2C transactions on loose wiring.
  mqtt.setServer(MQTT_SERVER, MQTT_PORT);
  mqtt.setBufferSize(256);

  hasBMP280 = bmp.begin(0x76);
  uint8_t bmpAddress = 0x76;
  if (!hasBMP280) {
    hasBMP280 = bmp.begin(0x77);
    bmpAddress = 0x77;
  }
  if (hasBMP280) {
    // Bosch-recommended weather-monitoring sampling/filter configuration.
    bmp.setSampling(Adafruit_BMP280::MODE_NORMAL,
                    Adafruit_BMP280::SAMPLING_X2,
                    Adafruit_BMP280::SAMPLING_X16,
                    Adafruit_BMP280::FILTER_X16,
                    Adafruit_BMP280::STANDBY_MS_500);
    Serial.printf("BMP280 ONLINE at 0x%02X (weather monitoring mode).\n", bmpAddress);
  } else {
    Serial.println("WARNING: BMP280 not detected; AS3935/MQTT continue with fallback environment.");
  }

  hasAS3935 = lightning.begin(Wire);
  if (hasAS3935) {
    lightning.resetSettings();
    delay(5);
    lightning.setIndoorOutdoor(INDOOR);
    lightning.setNoiseLevel(2);
    lightning.watchdogThreshold(2);
    lightning.spikeRejection(2);
    lightning.lightningThreshold(1);
    lightning.maskDisturber(true);  // Enable disturber rejection/masking.
    if (!lightning.calibrateOsc()) {
      Serial.println("WARNING: AS3935 oscillator calibration failed; check antenna tuning.");
    }
    pinMode(AS3935_IRQ_PIN, INPUT);
    attachInterrupt(digitalPinToInterrupt(AS3935_IRQ_PIN), onLightningInterrupt, RISING);
    Serial.println("AS3935 ONLINE at 0x03 (indoor mode, disturber rejection enabled).");
  } else {
    Serial.println("WARNING: AS3935 not detected at 0x03; environmental telemetry continues.");
    if (SIMULATE_AS3935_WHEN_ABSENT) {
      Serial.println("AS3935 SIMULATION ENABLED: publishing labeled calm lightning values.");
    }
  }

  if (hasBMP280 && hasAS3935) {
    Serial.println("BOOT STATUS: BMP280 ONLINE + AS3935 ONLINE | SDA=21 SCL=22 IRQ=4");
  } else {
    Serial.println("BOOT STATUS: DEGRADED SENSOR MODE | node will remain online");
  }

  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  lastWiFiAttemptMs = millis();
  Serial.println("Wi-Fi connection started (non-blocking).");
}

void loop() {
  manageWiFiAndMQTT();
  if (mqtt.connected()) mqtt.loop();

  if (lightningIrqPending) {
    lightningIrqPending = false;
    delay(2);  // Short register-settling delay, not a reconnect/blocking loop.
    handleLightningInterrupt();
  }

  const uint32_t now = millis();
  if (now - lastPublishMs >= PUBLISH_INTERVAL_MS) {
    lastPublishMs = now;
    publishTelemetry();
  }
  yield();  // Keep Wi-Fi/MQTT and watchdog servicing responsive.
}
