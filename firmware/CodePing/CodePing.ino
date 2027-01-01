#define PIN_DI  2
#define PIN_BL  3
#define PIN_CLK 4
#define PIN_LE  5
#define PIN_LED 13

bool padStates[65] = {false};

void updateHV507() {
  digitalWrite(PIN_LE, LOW);
  for (int i = 1; i <= 64; i++) {
    digitalWrite(PIN_DI, padStates[i] ? HIGH : LOW);
    digitalWrite(PIN_CLK, HIGH);
    digitalWrite(PIN_CLK, LOW);
  }
  digitalWrite(PIN_LE, HIGH);
  digitalWrite(PIN_LE, LOW);
}

void sendToHV507_Multi(int p1, int p2) {
  for (int i = 1; i <= 64; i++) {
    if ((p1 != 0 && i == p1) || (p2 != 0 && i == p2)) {
      padStates[i] = true;
    } else {
      padStates[i] = false;
    }
  }
  updateHV507();
}

void allOFF() {
  for(int i = 1; i <= 64; i++) padStates[i] = false;
  updateHV507();
}

void setup() {
  Serial.begin(115200);

  pinMode(PIN_DI,  OUTPUT);
  pinMode(PIN_BL,  OUTPUT);
  pinMode(PIN_CLK, OUTPUT);
  pinMode(PIN_LE,  OUTPUT);
  pinMode(PIN_LED, OUTPUT);

  digitalWrite(PIN_BL, LOW);
  allOFF();
  digitalWrite(PIN_BL, HIGH);
  digitalWrite(PIN_LED, LOW);
}

void loop() {
  if (Serial.available() > 0) {
    String cmd = Serial.readStringUntil('\n');
    cmd.trim();
    bool isCommandProcessed = false;

    if (cmd.startsWith("E:")) {
      for(int i = 1; i <= 64; i++) padStates[i] = false;

      String data = cmd.substring(2) + ",";

      int startIdx = 0;
      int commaIdx = data.indexOf(',');

      while (commaIdx != -1) {
        String padStr = data.substring(startIdx, commaIdx);
        int pad = padStr.toInt();

        if (pad >= 1 && pad <= 64) {
          padStates[pad] = true;
        }

        startIdx = commaIdx + 1;
        commaIdx = data.indexOf(',', startIdx);
      }

      updateHV507();
      isCommandProcessed = true;
    }
    else if (cmd.startsWith("ON:")) {
      int pad = cmd.substring(3).toInt();
      if (pad >= 1 && pad <= 64) padStates[pad] = true;
      updateHV507();
      isCommandProcessed = true;
    }
    else if (cmd.startsWith("OFF:")) {
      int pad = cmd.substring(4).toInt();
      if (pad >= 1 && pad <= 64) padStates[pad] = false;
      updateHV507();
      isCommandProcessed = true;
    }
    else if (cmd.startsWith("L:")) {
      int ledState = cmd.substring(2).toInt();
      digitalWrite(PIN_LED, ledState == 1 ? HIGH : LOW);
      isCommandProcessed = true;
    }
    else if (cmd.startsWith("SEQ:")) {
      String data = cmd.substring(4) + ",";
      int startIdx = 0;
      int commaIdx = data.indexOf(',');

      while (commaIdx != -1) {
        String padStr = data.substring(startIdx, commaIdx);
        int pad = padStr.toInt();

        if (pad >= 1 && pad <= 64) {
          sendToHV507_Multi(pad, 0);
          delay(3000);
        }

        startIdx = commaIdx + 1;
        commaIdx = data.indexOf(',', startIdx);
      }

      allOFF();
      isCommandProcessed = true;
    }
    else if (cmd.startsWith("SEQM:")) {
      const int MAX_DROPLETS = 8;
      const int MAX_STEPS = 32;
      static int dropletPad[MAX_DROPLETS][MAX_STEPS];
      static int dropletLen[MAX_DROPLETS];
      int numDroplets = 0;

      String data = cmd.substring(5) + ";";
      int segStart = 0;
      int semiIdx = data.indexOf(';');

      while (semiIdx != -1 && numDroplets < MAX_DROPLETS) {
        String segment = data.substring(segStart, semiIdx);
        int eqIdx = segment.indexOf('=');
        String padsStr = (eqIdx != -1 ? segment.substring(eqIdx + 1) : segment) + ",";

        int stepCount = 0;
        int padStart = 0;
        int commaIdx = padsStr.indexOf(',');
        while (commaIdx != -1 && stepCount < MAX_STEPS) {
          String padStr = padsStr.substring(padStart, commaIdx);
          int pad = padStr.toInt();
          if (pad >= 1 && pad <= 64) {
            dropletPad[numDroplets][stepCount] = pad;
            stepCount++;
          }
          padStart = commaIdx + 1;
          commaIdx = padsStr.indexOf(',', padStart);
        }

        dropletLen[numDroplets] = stepCount;
        numDroplets++;

        segStart = semiIdx + 1;
        semiIdx = data.indexOf(';', segStart);
      }

      int maxSteps = 0;
      for (int d = 0; d < numDroplets; d++) {
        if (dropletLen[d] > maxSteps) maxSteps = dropletLen[d];
      }

      for (int s = 0; s < maxSteps; s++) {
        for (int i = 1; i <= 64; i++) padStates[i] = false;

        for (int d = 0; d < numDroplets; d++) {
          if (dropletLen[d] == 0) continue;
          int idx = (s < dropletLen[d]) ? s : dropletLen[d] - 1;
          padStates[dropletPad[d][idx]] = true;
        }

        updateHV507();
        delay(1000);
      }

      allOFF();
      isCommandProcessed = true;
    }

    if (isCommandProcessed) Serial.println("ACK");
  }
}