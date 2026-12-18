// Bearing Diagnostics FIFO transport 0.1.0. ESP32 Dev Module compile target only.
// Wiring must be confirmed before flashing. No extra interrupt wire is assumed.
#include <Arduino.h>
#include <SPI.h>
#include <esp_timer.h>

static constexpr int PIN_SCK = 18, PIN_MISO = 19, PIN_MOSI = 23, PIN_CS = 5;
static constexpr uint8_t BW_RATE = 0x0F, DATA_FORMAT = 0x0B, FIFO_CTL = 0x90;
static constexpr char FW_ID[] = "bearing-fifo-0.1.0";
SPIClass sensor(VSPI);
SPISettings settings(5000000, MSBFIRST, SPI_MODE3);

struct Sample { uint32_t sequence; uint64_t read_us; int16_t xyz[3]; uint8_t flags; };
QueueHandle_t transmitQueue;
volatile uint32_t fifoRisk = 0, overrunSeen = 0, queueDrops = 0, readCount = 0;
volatile uint8_t maxFifo = 0;

void writeReg(uint8_t reg, uint8_t value) {
  sensor.beginTransaction(settings); digitalWrite(PIN_CS, LOW);
  sensor.transfer(reg); sensor.transfer(value);
  digitalWrite(PIN_CS, HIGH); sensor.endTransaction();
}
uint8_t readReg(uint8_t reg) {
  sensor.beginTransaction(settings); digitalWrite(PIN_CS, LOW);
  sensor.transfer(reg | 0x80); uint8_t value = sensor.transfer(0);
  digitalWrite(PIN_CS, HIGH); sensor.endTransaction(); return value;
}
void readXYZ(int16_t xyz[3]) {
  uint8_t b[6];
  sensor.beginTransaction(settings); digitalWrite(PIN_CS, LOW);
  sensor.transfer(0x32 | 0xC0);
  for (int i=0; i<6; ++i) b[i] = sensor.transfer(0);
  digitalWrite(PIN_CS, HIGH); sensor.endTransaction();
  // ADXL345 datasheet: >=5 us after a six-byte pop before next FIFO access.
  delayMicroseconds(5);
  for (int i=0; i<3; ++i) xyz[i] = int16_t(uint16_t(b[2*i]) | uint16_t(b[2*i+1]) << 8);
}
uint16_t crc16(const uint8_t *bytes, size_t n) {
  uint16_t crc = 0xFFFF;
  for (size_t i=0; i<n; ++i) {
    crc ^= uint16_t(bytes[i]) << 8;
    for (int j=0; j<8; ++j) crc = (crc & 0x8000) ? uint16_t((crc << 1)^0x1021) : uint16_t(crc << 1);
  }
  return crc;
}
void putLE(uint8_t *to, uint64_t value, int bytes) {
  for (int i=0; i<bytes; ++i) to[i] = uint8_t(value >> (8*i));
}
void acquireTask(void *) {
  uint32_t sequence = 0;
  bool queueLoss = false;
  for (;;) {
    uint8_t status = readReg(0x30); // INT_SOURCE: overrun observation, not exact lost-sample count.
    uint8_t count = readReg(0x39) & 0x3F;
    if (count > maxFifo) maxFifo = count;
    uint8_t flags = 0;
    if (status & 0x01) { ++overrunSeen; flags |= 0x01; }
    if (count >= 31) { ++fifoRisk; flags |= 0x02; }
    if (count > 32) count = 32;
    for (uint8_t i=0; i<count; ++i) {
      Sample s{};
      s.sequence = sequence++;
      readXYZ(s.xyz);
      s.read_us = uint64_t(esp_timer_get_time()); // FIFO pop/read time, NOT sample acquisition timestamp.
      s.flags = flags | (queueLoss ? 0x04 : 0);
      ++readCount;
      if (xQueueSend(transmitQueue, &s, 0) != pdTRUE) { ++queueDrops; queueLoss = true; }
      else queueLoss = false;
    }
    vTaskDelay(pdMS_TO_TICKS(1));
  }
}
void transmitTask(void *) {
  uint64_t lastReport = 0;
  uint32_t transmitted = 0;
  for (;;) {
    Sample s;
    if (xQueueReceive(transmitQueue, &s, pdMS_TO_TICKS(20)) == pdTRUE) {
      uint8_t b[24] = {'B', 'D', 2, s.flags};
      putLE(b+4, s.sequence, 4); putLE(b+8, s.read_us, 8);
      for (int i=0; i<3; ++i) putLE(b+16+2*i, uint16_t(s.xyz[i]), 2);
      putLE(b+22, crc16(b, 22), 2);
      Serial.write(b, sizeof(b));
      ++transmitted;
    }
    uint64_t now = esp_timer_get_time();
    if (now-lastReport >= 1000000) {
      lastReport = now;
      Serial.printf("#BD2 {\"protocol\":2,\"kind\":\"status\",\"uptime_us\":%llu,\"fifo_reads\":%lu,\"tx_samples\":%lu,\"overrun_observations\":%lu,\"fifo_risk_observations\":%lu,\"queue_drops\":%lu,\"max_fifo\":%u}\n",
          (unsigned long long)now, (unsigned long)readCount, (unsigned long)transmitted,
          (unsigned long)overrunSeen, (unsigned long)fifoRisk, (unsigned long)queueDrops, maxFifo);
    }
  }
}
void setup() {
  Serial.setTxBufferSize(4096);
  Serial.begin(921600);
  pinMode(PIN_CS, OUTPUT); digitalWrite(PIN_CS, HIGH);
  sensor.begin(PIN_SCK, PIN_MISO, PIN_MOSI, PIN_CS);
  delay(100);
  uint8_t id = readReg(0x00);
  writeReg(0x2D, 0x00); // standby
  writeReg(0x2C, BW_RATE); writeReg(0x31, DATA_FORMAT);
  writeReg(0x38, 0x00); // clear FIFO
  writeReg(0x38, FIFO_CTL); writeReg(0x2E, 0x01); // enable overrun status
  writeReg(0x2D, 0x08);
  uint8_t bw = readReg(0x2C), format = readReg(0x31), power = readReg(0x2D), fifo = readReg(0x38);
  bool ok = id == 0xE5 && bw == BW_RATE && format == DATA_FORMAT && power == 0x08 && fifo == FIFO_CTL;
  Serial.printf("#BD2 {\"protocol\":2,\"kind\":\"startup\",\"firmware\":\"%s\",\"ok\":%s,\"devid\":%u,\"bw_rate\":%u,\"data_format\":%u,\"power_ctl\":%u,\"fifo_ctl\":%u,\"odr_hz\":3200,\"range_g\":16,\"full_resolution\":true,\"scale_g\":0.0039,\"timestamp\":\"fifo_read_us_not_sample_time\"}\n",
       FW_ID, ok ? "true" : "false", id, bw, format, power, fifo);
  Serial.flush();
  if (!ok) { for (;;) delay(1000); }
  transmitQueue = xQueueCreate(256, sizeof(Sample));
  if (!transmitQueue) { for (;;) delay(1000); }
  // Classic dual-core ESP32 assumption; board identity must be confirmed before flash.
  xTaskCreatePinnedToCore(acquireTask, "sensor_fifo", 4096, nullptr, 3, nullptr, 1);
  xTaskCreatePinnedToCore(transmitTask, "serial_tx", 4096, nullptr, 2, nullptr, 0);
}
void loop() { delay(1000); }
