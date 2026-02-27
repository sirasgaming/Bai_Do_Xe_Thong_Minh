#include <SPI.h>
#include <MFRC522.h>
#include <ESP32Servo.h>

// ====== Cấu hình RC522 ======
#define SS_IN   16    // SDA/SS module IN
#define RST_IN  17    // RST module IN
#define SS_OUT  2     // SDA/SS module OUT
#define RST_OUT 5     // RST module OUT

// ====== Cảm biến hồng ngoại cổng ======
#define IR_IN_PIN   4    // Cảm biến IN
#define IR_OUT_PIN  35   // Cảm biến OUT

// ====== Cảm biến hồng ngoại ô đỗ ======
#define PARK1_PIN   25    // Ô số 1
#define PARK2_PIN   22    // Ô số 2
#define PARK3_PIN   21    // Ô số 3

// ====== LED chỉ báo ô đỗ xe ======
#define LED_PARK1_PIN  27  // LED cho ô số 1
#define LED_PARK2_PIN  26  // LED cho ô số 2
#define LED_PARK3_PIN  14  // LED cho ô số 3

// ====== Servo ======
#define SERVO_IN_PIN   12
#define SERVO_OUT_PIN  13

MFRC522 rfid_in(SS_IN, RST_IN);
MFRC522 rfid_out(SS_OUT, RST_OUT);

Servo servo_in;
Servo servo_out;

// Trạng thái cảm biến cổng
int last_ir_in = HIGH;
int last_ir_out = HIGH;
unsigned long last_trigger_in = 0;
unsigned long last_trigger_out = 0;
const unsigned long debounce_time = 300;  // ms

// Trạng thái cảm biến ô đỗ xe
int last_park1 = HIGH;
int last_park2 = HIGH;
int last_park3 = HIGH;

// Cờ điều khiển vào/ra (Tự động)
bool xe_vao_san_sang = false;
bool xe_ra_san_sang = false;

// Thời gian giữ servo (chế độ tự động)
const unsigned long servo_hold_time = 2000; // ms

unsigned long servo_in_start = 0;
unsigned long servo_out_start = 0;

// Trạng thái servo
bool servo_in_open = false;
bool servo_out_open = false;

// === CỜ CHẾ ĐỘ THỦ CÔNG (QUAN TRỌNG) ===
bool manual_open_in = false;  // True = Mở thủ công (giữ mãi)
bool manual_open_out = false; // True = Mở thủ công (giữ mãi)

// Biến lưu trạng thái ô đỗ cuối cùng đã gửi
String last_park_status = "";

// Cho phép mở servo OUT (Logic tự động)
bool allow_open_out = false;

// Biến lưu RFID
String last_rfid_in = "";
unsigned long last_rfid_in_time = 0;
String pending_out_code = "";

void setup() {
  Serial.begin(9600);
  SPI.begin();

  // RFID module
  pinMode(SS_IN, OUTPUT);   digitalWrite(SS_IN, HIGH);   rfid_in.PCD_Init();
  pinMode(SS_OUT, OUTPUT);  digitalWrite(SS_OUT, HIGH);  rfid_out.PCD_Init();

  // Cảm biến hồng ngoại
  pinMode(IR_IN_PIN, INPUT_PULLUP);
  pinMode(IR_OUT_PIN, INPUT_PULLUP);
  pinMode(PARK1_PIN, INPUT_PULLUP);
  pinMode(PARK2_PIN, INPUT_PULLUP);
  pinMode(PARK3_PIN, INPUT_PULLUP);

  // LED
  pinMode(LED_PARK1_PIN, OUTPUT); digitalWrite(LED_PARK1_PIN, LOW);
  pinMode(LED_PARK2_PIN, OUTPUT); digitalWrite(LED_PARK2_PIN, LOW);
  pinMode(LED_PARK3_PIN, OUTPUT); digitalWrite(LED_PARK3_PIN, LOW);

  // Servo
  servo_in.setPeriodHertz(50);
  servo_out.setPeriodHertz(50);
  servo_in.attach(SERVO_IN_PIN, 500, 2400);
  servo_out.attach(SERVO_OUT_PIN, 500, 2400);
  
  // Đóng ban đầu
  servo_in.write(90);  
  servo_out.write(0);

  Serial.println("Hệ thống đã sẵn sàng...");
}

void loop() {
  int ir_in_state = digitalRead(IR_IN_PIN);
  int ir_out_state = digitalRead(IR_OUT_PIN);
  int park1_state = digitalRead(PARK1_PIN);
  int park2_state = digitalRead(PARK2_PIN);
  int park3_state = digitalRead(PARK3_PIN);
  unsigned long now = millis();

  // ==========================================================
  // 1. XỬ LÝ LỆNH TỪ PYTHON
  // ==========================================================
  if (Serial.available() > 0) {
    String cmd = Serial.readStringUntil('\n');
    cmd.trim();

    // --- LỆNH THỦ CÔNG (MỞ MÃI MÃI) ---
    if (cmd == "OPEN_IN") {
      servo_in.write(0);       
      servo_in_open = true;
      manual_open_in = true;    // Kích hoạt chế độ thủ công
      Serial.println("[MANUAL] MO CONG VAO (GIU)");
    }
    else if (cmd == "CLOSE_IN") {
      servo_in.write(90);       
      servo_in_open = false;
      manual_open_in = false;   // Tắt chế độ thủ công
      Serial.println("[MANUAL] DONG CONG VAO");
    }
    else if (cmd == "OPEN_OUT") {
      servo_out.write(90);      
      servo_out_open = true;
      manual_open_out = true;   // Kích hoạt chế độ thủ công
      Serial.println("[MANUAL] MO CONG RA (GIU)");
    }
    else if (cmd == "CLOSE_OUT") {
      servo_out.write(0);       
      servo_out_open = false;
      manual_open_out = false;  // Tắt chế độ thủ công
      Serial.println("[MANUAL] DONG CONG RA");
    }

    // --- LỆNH TỰ ĐỘNG (TỪ CODE PYTHON KHI QUẸT THẺ) ---
    else if (cmd == "AUTO_OPEN_IN") {
      servo_in.write(0);
      servo_in_open = true;
      servo_in_start = now;
      manual_open_in = false;   // Đảm bảo không phải thủ công
      xe_vao_san_sang = false;
    }
    else if (cmd == "AUTO_OPEN_OUT") {
      servo_out.write(90);
      servo_out_open = true;
      servo_out_start = now;
      manual_open_out = false;  // Đảm bảo không phải thủ công
      xe_ra_san_sang = false;
      pending_out_code = "";
    }
  }

  // ==========================================================
  // 2. LOGIC TỰ ĐỘNG (CẢM BIẾN & RFID)
  // ==========================================================
  
  // ----- CỔNG VÀO -----
  static bool in_triggered = false;
  if (ir_in_state == LOW && last_ir_in == HIGH && (now - last_trigger_in > debounce_time)) {
    Serial.println("IN_TRIGGER");
    in_triggered = true;
    last_trigger_in = now;
  }
  last_ir_in = ir_in_state;

  if (!servo_in_open) {
    String rfid_code = readRFID_IN();
    if (rfid_code.length() > 0) {
      if (last_rfid_in == "" || last_rfid_in == rfid_code || in_triggered) {
        Serial.print("IN:");
        Serial.println(rfid_code);
        last_rfid_in = rfid_code;
        in_triggered = false;
        
        // Mở tạm thời (tự động)
        servo_in.write(0);
        servo_in_open = true;
        servo_in_start = now;
        manual_open_in = false; // Chế độ tự động
      }
    }
  }

  // ----- CỔNG RA -----
  if (ir_out_state == LOW && last_ir_out == HIGH && (now - last_trigger_out > debounce_time)) {
    Serial.println("OUT_TRIGGER");
    xe_ra_san_sang = true;
    last_trigger_out = now;
  }
  last_ir_out = ir_out_state;

  if (xe_ra_san_sang && !servo_out_open) {
    String out_code = readRFID_OUT();
    if (out_code.length() > 0) {
      Serial.print("OUT:");
      Serial.println(out_code);
      pending_out_code = out_code;
    }
  }

  // ==========================================================
  // 3. ĐÓNG CỔNG TỰ ĐỘNG (CHỈ KHI KHÔNG PHẢI THỦ CÔNG)
  // ==========================================================
  
  // Cổng vào: Mở & Hết giờ & Không phải thủ công -> Đóng
  if (servo_in_open && (now - servo_in_start >= servo_hold_time) && !manual_open_in) {
    servo_in.write(90);
    servo_in_open = false;
  }

  // Cổng ra: Mở & Hết giờ & Không phải thủ công -> Đóng
  if (servo_out_open && (now - servo_out_start >= servo_hold_time) && !manual_open_out) {
    servo_out.write(0);
    servo_out_open = false;
  }

  // ==========================================================
  // 4. LED & TRẠNG THÁI Ô ĐỖ
  // ==========================================================
  digitalWrite(LED_PARK1_PIN, park1_state == LOW ? HIGH : LOW);
  digitalWrite(LED_PARK2_PIN, park2_state == LOW ? HIGH : LOW);
  digitalWrite(LED_PARK3_PIN, park3_state == LOW ? HIGH : LOW);

  String current_park_status = "";
  current_park_status += (park1_state == LOW ? "1" : "0");
  current_park_status += (park2_state == LOW ? "1" : "0");
  current_park_status += (park3_state == LOW ? "1" : "0");

  if (current_park_status != last_park_status) {
    Serial.print("PARK:");
    Serial.println(current_park_status);
    last_park_status = current_park_status;
  }

  delay(30);
}

// ===== CÁC HÀM RFID (GIỮ NGUYÊN) =====
String readRFID_IN() {
  digitalWrite(SS_OUT, HIGH); digitalWrite(SS_IN, LOW);
  String uidStr = "";
  if (rfid_in.PICC_IsNewCardPresent() && rfid_in.PICC_ReadCardSerial()) {
    uidStr = getUID(rfid_in);
    rfid_in.PICC_HaltA(); rfid_in.PCD_StopCrypto1(); delay(200);
  }
  digitalWrite(SS_IN, HIGH);
  return uidStr;
}

String readRFID_OUT() {
  digitalWrite(SS_IN, HIGH); digitalWrite(SS_OUT, LOW);
  String uidStr = "";
  if (rfid_out.PICC_IsNewCardPresent() && rfid_out.PICC_ReadCardSerial()) {
    uidStr = getUID(rfid_out);
    rfid_out.PICC_HaltA(); rfid_out.PCD_StopCrypto1(); delay(200);
  }
  digitalWrite(SS_OUT, HIGH);
  return uidStr;
}

String getUID(MFRC522 &reader) {
  String uid = "";
  for (byte i = 0; i < reader.uid.size; i++) {
    if (reader.uid.uidByte[i] < 0x10) uid += "0";
    uid += String(reader.uid.uidByte[i], HEX);
  }
  uid.toUpperCase();
  return uid;
}