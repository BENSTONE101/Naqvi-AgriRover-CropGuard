/*
 * CropGuard AI — 4-Channel Precision Pesticide Sprayer Controller (Arduino / ESP32)
 *
 * Receives commands over USB Serial at 115200 baud from CropGuard AI desktop app:
 *   SPRAY:0  -> All nozzles OFF (Healthy / Standby)
 *   SPRAY:1  -> Nozzle 1 ON  (Broad-Spectrum Fungicide)
 *   SPRAY:2  -> Nozzle 2 ON  (Copper Bactericide)
 *   SPRAY:3  -> Nozzle 3 ON  (Sulfur / Triazole Fungicide)
 *   SPRAY:4  -> Nozzle 4 ON  (Miticide / Vector Control)
 *
 * Safety watchdog: automatically shuts all relays OFF if no command is received for 3 seconds.
 */

const int RELAY_PINS[4] = {4, 5, 6, 7};  // Connect to 4-channel relay module IN1..IN4
const bool RELAY_ACTIVE_LOW = true;       // Most 5V relay modules are active LOW
const unsigned long WATCHDOG_MS = 3000;

int activeChannel = 0;
unsigned long lastCommandMs = 0;

void setNozzle(int channel) {
  activeChannel = (channel >= 1 && channel <= 4) ? channel : 0;
  for (int i = 0; i < 4; i++) {
    bool on = (activeChannel == (i + 1));
    int level = RELAY_ACTIVE_LOW ? (on ? LOW : HIGH) : (on ? HIGH : LOW);
    digitalWrite(RELAY_PINS[i], level);
  }
  Serial.print("ACK:SPRAY:");
  Serial.println(activeChannel);
}

void setup() {
  Serial.begin(115200);
  for (int i = 0; i < 4; i++) {
    pinMode(RELAY_PINS[i], OUTPUT);
  }
  setNozzle(0);
  Serial.println("CROPGUARD_READY");
}

void loop() {
  if (Serial.available()) {
    String cmd = Serial.readStringUntil('\n');
    cmd.trim();
    if (cmd.startsWith("SPRAY:")) {
      int ch = cmd.substring(6).toInt();
      lastCommandMs = millis();
      setNozzle(ch);
    }
  }

  // Failsafe auto-shutoff if host disconnects
  if (activeChannel != 0 && (millis() - lastCommandMs > WATCHDOG_MS)) {
    setNozzle(0);
  }
}
