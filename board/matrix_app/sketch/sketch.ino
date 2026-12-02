// Learning When to Escalate: the gate's decision on the UNO Q's 8x13 LED matrix.
//
// board/demo.py (Linux side) calls "l2e_show" through the Arduino router with one int:
//   0 = blank, 1 = allow (check mark), 2 = block (X), 3 = escalate (question mark, blinking)
// Run it as an app from Arduino App Lab (see docs/Arduino.md) and keep that app running during the demo.

#include <Arduino_LED_Matrix.h>
#include "Arduino_RouterBridge.h"

Arduino_LED_Matrix matrix;

uint8_t ALLOW[104] = {
  0,0,0,0,0,0,0,0,0,0,0,1,1,
  0,0,0,0,0,0,0,0,0,0,1,1,0,
  0,0,0,0,0,0,0,0,0,1,1,0,0,
  1,1,0,0,0,0,0,0,1,1,0,0,0,
  0,1,1,0,0,0,0,1,1,0,0,0,0,
  0,0,1,1,0,0,1,1,0,0,0,0,0,
  0,0,0,1,1,1,1,0,0,0,0,0,0,
  0,0,0,0,1,1,0,0,0,0,0,0,0
};
uint8_t BLOCK[104] = {
  0,0,1,1,0,0,0,0,0,1,1,0,0,
  0,0,0,1,1,0,0,0,1,1,0,0,0,
  0,0,0,0,1,1,0,1,1,0,0,0,0,
  0,0,0,0,0,1,1,1,0,0,0,0,0,
  0,0,0,0,0,1,1,1,0,0,0,0,0,
  0,0,0,0,1,1,0,1,1,0,0,0,0,
  0,0,0,1,1,0,0,0,1,1,0,0,0,
  0,0,1,1,0,0,0,0,0,1,1,0,0
};
uint8_t ASK[104] = {
  0,0,0,0,1,1,1,1,1,0,0,0,0,
  0,0,0,1,1,0,0,0,1,1,0,0,0,
  0,0,0,0,0,0,0,0,1,1,0,0,0,
  0,0,0,0,0,0,0,1,1,0,0,0,0,
  0,0,0,0,0,0,1,1,0,0,0,0,0,
  0,0,0,0,0,0,1,1,0,0,0,0,0,
  0,0,0,0,0,0,0,0,0,0,0,0,0,
  0,0,0,0,0,0,1,1,0,0,0,0,0
};
uint8_t BLANK[104] = {0};

int mode = 0;            // what is on the matrix now
bool askOn = true;       // blink phase for the question mark
unsigned long lastBlink = 0;

void draw(int m) {
  if (m == 1) matrix.draw(ALLOW);
  else if (m == 2) matrix.draw(BLOCK);
  else if (m == 3) matrix.draw(ASK);
  else matrix.draw(BLANK);
}

// Called from Linux; provide_safe runs it in the main loop, so drawing here is safe.
void l2e_show(int m) {
  mode = (m >= 0 && m <= 3) ? m : 0;
  askOn = true;
  lastBlink = millis();
  draw(mode);
}

void setup() {
  matrix.begin();
  matrix.setGrayscaleBits(1);
  matrix.draw(BLANK);
  Bridge.begin();
  Bridge.provide_safe("l2e_show", l2e_show);
}

void loop() {
  if (mode == 3 && millis() - lastBlink >= 450) {   // blink "?" while waiting for the reviewer
    lastBlink = millis();
    askOn = !askOn;
    matrix.draw(askOn ? ASK : BLANK);
  }
  delay(10);
}
