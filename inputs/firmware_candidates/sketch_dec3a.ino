#include <SPI.h>

// Chân SPI (VSPI) của ESP32
#define PIN_SCK   18
#define PIN_MISO  19
#define PIN_MOSI  23
#define PIN_CS    5

// Thanh ghi ADXL345
#define REG_DEVID       0x00
#define REG_BW_RATE     0x2C
#define REG_POWER_CTL   0x2D
#define REG_DATA_FORMAT 0x31
#define REG_DATAX0      0x32

// Bit lệnh SPI
#define READ_BIT   0x80
#define MULTI_BIT  0x40

// Hệ số: full resolution ~ 3.9 mg/LSB
const float SCALE_G = 0.0039f;

SPIClass spi(VSPI);
// ADXL345 dùng SPI mode 3, tối đa 5 MHz
SPISettings adxlSettings(5000000, MSBFIRST, SPI_MODE3);

void writeReg(uint8_t reg, uint8_t val) {
  spi.beginTransaction(adxlSettings);
  digitalWrite(PIN_CS, LOW);
  spi.transfer(reg);
  spi.transfer(val);
  digitalWrite(PIN_CS, HIGH);
  spi.endTransaction();
}

uint8_t readReg(uint8_t reg) {
  spi.beginTransaction(adxlSettings);
  digitalWrite(PIN_CS, LOW);
  spi.transfer(reg | READ_BIT);
  uint8_t val = spi.transfer(0x00);
  digitalWrite(PIN_CS, HIGH);
  spi.endTransaction();
  return val;
}

void readXYZ(int16_t &x, int16_t &y, int16_t &z) {
  uint8_t buf[6];
  spi.beginTransaction(adxlSettings);
  digitalWrite(PIN_CS, LOW);
  spi.transfer(REG_DATAX0 | READ_BIT | MULTI_BIT);
  for (int i = 0; i < 6; i++) buf[i] = spi.transfer(0x00);
  digitalWrite(PIN_CS, HIGH);
  spi.endTransaction();

  x = (int16_t)((buf[1] << 8) | buf[0]);
  y = (int16_t)((buf[3] << 8) | buf[2]);
  z = (int16_t)((buf[5] << 8) | buf[4]);
}

void setup() {
  Serial.begin(921600);
  pinMode(PIN_CS, OUTPUT);
  digitalWrite(PIN_CS, HIGH);
  spi.begin(PIN_SCK, PIN_MISO, PIN_MOSI, PIN_CS);
  delay(100);

  // Kiểm tra kết nối: DEVID phải là 0xE5
  uint8_t id = readReg(REG_DEVID);
  Serial.print("DEVID = 0x");
  Serial.println(id, HEX);
  if (id != 0xE5) {
    Serial.println("Khong tim thay ADXL345, kiem tra lai day!");
    while (true) delay(1000);
  }

  writeReg(REG_BW_RATE, 0x0F);      // ODR 3200 Hz
  writeReg(REG_DATA_FORMAT, 0x0B);  // Full resolution, +-16g
  writeReg(REG_POWER_CTL, 0x08);    // Bat che do do (Measure)

  Serial.println("t_us,ax_g,ay_g,az_g");
}

void loop() {
  int16_t x, y, z;
  readXYZ(x, y, z);

  Serial.print(micros());
  Serial.print(',');
  Serial.print(x * SCALE_G, 4);
  Serial.print(',');
  Serial.print(y * SCALE_G, 4);
  Serial.print(',');
  Serial.println(z * SCALE_G, 4);
}