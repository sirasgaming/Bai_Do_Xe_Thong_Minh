import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk, ImageDraw, ImageFont
from easyocr import Reader
from ultralytics import YOLO
import threading
from datetime import datetime
import serial
import time
import sys
import os
import warnings

# CẤU HÌNH HỆ THỐNG 
warnings.filterwarnings("ignore")

# 1. Cấu hình Camera & Cổng Com
CAM_IN_INDEX = 0       
CAM_OUT_INDEX = 1      
RFID_PORT = "COM3"     
RFID_BAUDRATE = 9600

# 2. Cấu hình AI
MODEL_PATH = r'D:\xu_li_anh_bien_so\test\AI_BienSoXe\runs\detect\train_400_images\weights\best.pt'
CONF_THRESHOLD = 0.5 
OCR_INTERVAL = 3       

# 3. Cấu hình hiển thị
FRAME_W, FRAME_H = 640, 360 
DISPLAY_W, DISPLAY_H = 320, 180 
LOGO_H = 120  

# ĐƯỜNG DẪN LOGO
LOGO_PATH_IN = r"D:\xu_li_anh_bien_so\test\logo.jpg"       
LOGO_PATH_OUT = r"D:\xu_li_anh_bien_so\test\logoptit.jpg" 

#SỐ LƯỢNG XE TỐI ĐA
MAX_PARKING_SIZE = 3   

def create_placeholder_logo(text, width, height, bg_color):
    img = Image.new('RGB', (width, height), color=bg_color)
    draw = ImageDraw.Draw(img)
    try: font = ImageFont.truetype("arial.ttf", 20)
    except: font = ImageFont.load_default()
    bbox = draw.textbbox((0, 0), text, font=font)
    text_w, text_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(((width - text_w) / 2, (height - text_h) / 2), text, fill=(100,100,100), font=font)
    return ImageTk.PhotoImage(img)

def load_logo_from_file(path, target_w, target_h, bg_color_hex):
    try:
        bg_color_rgb = tuple(int(bg_color_hex.lstrip('#')[i:i+2], 16) for i in (0, 2, 4))
        valid_exts = ['.png', '.jpg', '.jpeg', '.bmp']
        final_path = path
        if not os.path.exists(path):
            found = False
            for ext in valid_exts:
                if os.path.exists(path + ext):
                    final_path = path + ext
                    found = True
                    break
            if not found:
                return create_placeholder_logo("NO LOGO", target_w, target_h, bg_color_rgb)
        else:
            final_path = path

        pil_img = Image.open(final_path)
        w, h = pil_img.size
        scale = min(target_w / w, target_h / h)
        new_w = int(w * scale)
        new_h = int(h * scale)
        
        pil_img = pil_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
        bg_img = Image.new('RGB', (target_w, target_h), color=bg_color_rgb)
        x_offset = (target_w - new_w) // 2
        y_offset = (target_h - new_h) // 2
        
        if pil_img.mode == 'RGBA':
            bg_img.paste(pil_img, (x_offset, y_offset), pil_img)
        else:
            bg_img.paste(pil_img, (x_offset, y_offset))
        return ImageTk.PhotoImage(bg_img)
    except Exception as e:
        print(f"[LOGO] Lỗi load {path}: {e}")
        bg_color_rgb = tuple(int(bg_color_hex.lstrip('#')[i:i+2], 16) for i in (0, 2, 4))
        return create_placeholder_logo("ERR", target_w, target_h, bg_color_rgb)

#LOGIC XỬ LÝ ẢNH & OCR 
def smart_correction(text, is_top_line=False):
    text = ''.join(e for e in text if e.isalnum()).upper()
    text_list = list(text)
    dict_char_to_num = {'O': '0', 'Q': '0', 'D': '0', 'Z': '2', 'B': '8', 'S': '5', 'G': '6', 'I': '1', 'L': '1', 'A': '4'}
    dict_num_to_char = {'0': 'O', '2': 'Z', '8': 'B', '5': 'S', '6': 'G', '1': 'I', '4': 'A'}
    if is_top_line:
        for i in range(min(len(text), 2)):
            if text_list[i] in dict_char_to_num: text_list[i] = dict_char_to_num[text_list[i]]
        if len(text) >= 3:
            if text_list[2] in dict_num_to_char: text_list[2] = dict_num_to_char[text_list[2]]
            if text_list[2] in ['S', '5']: text_list[2] = 'G'
    else:
        for i in range(len(text)):
            if text_list[i] in dict_char_to_num: text_list[i] = dict_char_to_num[text_list[i]]
    return "".join(text_list)

def preprocess_plate(img):
    h, w = img.shape[:2]
    img = img[int(h*0.08):int(h*0.92), int(w*0.05):int(w*0.95)]
    img = cv2.resize(img, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.ones((3, 3), np.uint8)
    binary = cv2.erode(binary, kernel, iterations=1)
    binary = cv2.copyMakeBorder(binary, 15, 15, 15, 15, cv2.BORDER_CONSTANT, value=255)
    return binary

def split_plate_string(plate):
    if '-' in plate: return plate.split('-', 1)
    if len(plate) >= 7:
        for i, char in enumerate(plate):
            if i > 2 and char.isdigit() and plate[i-1].isalpha(): return plate[:i], plate[i:]
        return plate[:3], plate[3:]
    return plate, ""

# CLASS RFID 
class RFIDSensor:
    def __init__(self, port, baudrate, callback=None):
        self.ser = None
        self.callback = callback
        self.running = True
        self.is_connected = False
        try:
            self.ser = serial.Serial(port, baudrate, timeout=1)
            self.is_connected = True
            print(f"[RFID] Kết nối thành công: {port}")
            threading.Thread(target=self.listen, daemon=True).start()
        except Exception as e:
            print(f"[RFID] Lỗi kết nối: {e}")
            self.ser = None; self.is_connected = False

    def listen(self):
        while self.running and self.ser:
            try:
                if self.ser.in_waiting:
                    line = self.ser.readline().decode('utf-8', errors='ignore').strip()
                    if line and self.callback: self.callback(line)
                else: time.sleep(0.05)
            except Exception: self.is_connected = False; time.sleep(0.5)

    def close(self):
        self.running = False
        if self.ser:
            try: self.ser.close()
            except: pass

#  GIAO DIỆN CHÍNH
class ParkingApp:
    def __init__(self, window):
        self.window = window
        self.window.title("HỆ THỐNG GIỮ XE THÔNG MINH (PRO VERSION)")
        self.window.geometry("1400x850")
        self.window.configure(bg="#F0F8FF")

        self.parking_db = {} 
        self.last_plate_in = ""; self.last_plate_out = ""
        self.last_plate_in_time = None; self.last_plate_out_time = None
        self.last_rfid_in = None; self.last_in_trigger_time = None
        
        self.last_alert_msg_stored = "" 

        self.ln1_in = tk.StringVar(value="RFID: ---")
        self.ln2_in = tk.StringVar(value="---")
        self.ln1_out = tk.StringVar(value="RFID: ---")
        self.ln2_out = tk.StringVar(value="---")
        self.alert_msg = tk.StringVar(value="HỆ THỐNG SẴN SÀNG")

        # Load Logo
        self.logo_in_img = load_logo_from_file(LOGO_PATH_IN, DISPLAY_W, LOGO_H, "#E6F2FF")
        self.logo_out_img = load_logo_from_file(LOGO_PATH_OUT, DISPLAY_W, LOGO_H, "#FFE6E6")

        print(">> Đang tải YOLO & EasyOCR...")
        try:
            self.yolo = YOLO(MODEL_PATH)
            self.reader = Reader(['en'], gpu=False, verbose=False, quantize=True)
            print(">> AI đã sẵn sàng!")
        except Exception as e:
            print(f"Lỗi tải AI: {e}")
            self.yolo = None

        self.ocr_lock_in = threading.Lock()
        self.ocr_lock_out = threading.Lock()
        self.ocr_busy_in = False
        self.ocr_busy_out = False
        self.frame_id_in = 0
        self.frame_id_out = 0

        self._setup_ui()

        self.cap_in = cv2.VideoCapture(CAM_IN_INDEX, cv2.CAP_DSHOW)
        self.cap_out = cv2.VideoCapture(CAM_OUT_INDEX, cv2.CAP_DSHOW)
        self._config_camera(self.cap_in)
        self._config_camera(self.cap_out)

        self.rfid = RFIDSensor(RFID_PORT, RFID_BAUDRATE, self.handle_rfid)

        self.running = True
        self._camera_loop()
        self._health_check_loop()

    def _config_camera(self, cap):
        if cap and cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
            cap.set(cv2.CAP_PROP_EXPOSURE, -5.0)

    def _setup_ui(self):
        tk.Label(self.window, text="HỆ THỐNG QUẢN LÝ BÃI ĐỖ XE", font=("Segoe UI", 24, "bold"), bg="#005A9E", fg="white", pady=10).pack(fill="x")
        
        #  THANH TRẠNG THÁI CHUNG 
        self.frame_alert = tk.Frame(self.window, bg="#32CD32")
        self.frame_alert.pack(fill="x", padx=10, pady=5)
        self.lbl_alert = tk.Label(self.frame_alert, textvariable=self.alert_msg, font=("Arial", 14, "bold"), bg="#32CD32", fg="white", pady=5)
        self.lbl_alert.pack()

        main_frame = tk.Frame(self.window, bg="#F0F8FF")
        main_frame.pack(fill="both", expand=True, padx=10, pady=5)

        #  CỘT TRÁI: CỔNG VÀO
        frame_in = tk.LabelFrame(main_frame, text="CỔNG VÀO", bg="#E6F2FF", font=("Arial", 11, "bold"))
        frame_in.pack(side="left", fill="both", expand=True, padx=5)
        
        self.lbl_video_in = tk.Label(frame_in, bg="#000", width=DISPLAY_W, height=DISPLAY_H)
        self.lbl_video_in.pack(padx=5, pady=5)
        
        tk.Label(frame_in, textvariable=self.ln1_in, font=("Arial", 12), bg="#E6F2FF", fg="blue").pack()
        tk.Label(frame_in, textvariable=self.ln2_in, font=("Arial", 22, "bold"), bg="#E6F2FF", fg="red").pack(pady=5)
        
        frame_btn_in = tk.LabelFrame(frame_in, text="ĐIỀU KHIỂN VÀO", bg="#E6F2FF", font=("Arial", 10))
        frame_btn_in.pack(side="bottom", fill="x", padx=5, pady=5)
        # Nút thủ công vẫn gửi OPEN_IN / CLOSE_IN
        tk.Button(frame_btn_in, text="MỞ VÀO", bg="#4CAF50", fg="white", font=("Arial", 10, "bold"), height=2,
                  command=lambda: self._send_manual_cmd("OPEN_IN", "MỞ CỔNG VÀO")).pack(side="left", expand=True, fill="x", padx=2)
        tk.Button(frame_btn_in, text="ĐÓNG VÀO", bg="#FF9800", fg="white", font=("Arial", 10, "bold"), height=2,
                  command=lambda: self._send_manual_cmd("CLOSE_IN", "ĐÓNG CỔNG VÀO")).pack(side="right", expand=True, fill="x", padx=2)
        
        tk.Label(frame_in, image=self.logo_in_img, bg="#E6F2FF").pack(side="bottom", pady=20)


        # CỘT GIỮA: THÔNG TIN
        frame_center = tk.Frame(main_frame, bg="#F0F8FF", width=350)
        frame_center.pack(side="left", fill="both", expand=True, padx=5)
        
        # 1. Số lượng xe
        frame_info = tk.LabelFrame(frame_center, text="THÔNG TIN BÃI", bg="#FFF", font=("Arial", 11, "bold"))
        frame_info.pack(fill="x", pady=5)
        self.lbl_count = tk.Label(frame_info, text=f"Xe: 0/{MAX_PARKING_SIZE}", font=("Arial", 16, "bold"), bg="#FFF", fg="#333")
        self.lbl_count.pack(pady=10)
        
        # 2. Danh sách xe (Ngắn)
        frame_list = tk.LabelFrame(frame_center, text="XE TRONG BÃI", bg="#FFF", font=("Arial", 11, "bold"))
        frame_list.pack(fill="x", pady=2) 
        scrollbar = tk.Scrollbar(frame_list)
        scrollbar.pack(side="right", fill="y")
        self.list_parking = tk.Listbox(frame_list, font=("Consolas", 11), height=5, yscrollcommand=scrollbar.set)
        self.list_parking.pack(fill="both", expand=True, padx=5, pady=5)
        scrollbar.config(command=self.list_parking.yview)

        # 3. CẢNH BÁO HỆ THỐNG
        frame_warning = tk.LabelFrame(frame_center, text="CẢNH BÁO HỆ THỐNG", bg="#FFF", fg="red", font=("Arial", 11, "bold"))
        frame_warning.pack(fill="x", pady=2)
        self.list_warning = tk.Listbox(frame_warning, font=("Arial", 10, "bold"), height=4, fg="red", bg="#FFF0F0")
        self.list_warning.pack(fill="both", expand=True, padx=5, pady=5)

        # 4. Nhật ký hoạt động
        frame_log = tk.LabelFrame(frame_center, text="NHẬT KÝ HOẠT ĐỘNG", bg="#FFF", fg="#005A9E", font=("Arial", 11, "bold"))
        frame_log.pack(fill="both", expand=True, pady=2)
        
        self.txt_log = tk.Text(frame_log, height=5, font=("Consolas", 9), state="disabled")
        self.txt_log.pack(fill="both", expand=True, padx=5, pady=5)
        
        self.txt_log.tag_config("IN", foreground="blue")    
        self.txt_log.tag_config("OUT", foreground="green")  
        self.txt_log.tag_config("ERROR", foreground="red")  
        self.txt_log.tag_config("INFO", foreground="black") 

        tk.Button(frame_center, text="THOÁT HỆ THỐNG", bg="red", fg="white", font=("Arial", 10, "bold"), command=self._on_close).pack(fill="x", pady=5)


        #  CỘT PHẢI: CỔNG RA 
        frame_out = tk.LabelFrame(main_frame, text="CỔNG RA", bg="#FFE6E6", font=("Arial", 11, "bold"))
        frame_out.pack(side="left", fill="both", expand=True, padx=5)
        
        self.lbl_video_out = tk.Label(frame_out, bg="#000", width=DISPLAY_W, height=DISPLAY_H)
        self.lbl_video_out.pack(padx=5, pady=5)
        
        tk.Label(frame_out, textvariable=self.ln1_out, font=("Arial", 12), bg="#FFE6E6", fg="blue").pack()
        tk.Label(frame_out, textvariable=self.ln2_out, font=("Arial", 22, "bold"), bg="#FFE6E6", fg="red").pack(pady=5)
        
        frame_btn_out = tk.LabelFrame(frame_out, text="ĐIỀU KHIỂN RA", bg="#FFE6E6", font=("Arial", 10))
        frame_btn_out.pack(side="bottom", fill="x", padx=5, pady=5)
        # Nút thủ công vẫn gửi OPEN_OUT / CLOSE_OUT
        tk.Button(frame_btn_out, text="MỞ RA", bg="#4CAF50", fg="white", font=("Arial", 10, "bold"), height=2,
                  command=lambda: self._send_manual_cmd("OPEN_OUT", "MỞ CỔNG RA")).pack(side="left", expand=True, fill="x", padx=2)
        tk.Button(frame_btn_out, text="ĐÓNG RA", bg="#FF9800", fg="white", font=("Arial", 10, "bold"), height=2,
                  command=lambda: self._send_manual_cmd("CLOSE_OUT", "ĐÓNG CỔNG RA")).pack(side="right", expand=True, fill="x", padx=2)
        
        tk.Label(frame_out, image=self.logo_out_img, bg="#FFE6E6").pack(side="bottom", pady=20)

    # HÀM GHI NHẬT KÝ THÔNG MINH 
    def _log_system(self, message, tag="INFO", clean_rfid=None):
        t = datetime.now().strftime("%H:%M:%S")
        self.txt_log.config(state=tk.NORMAL)
        
        # Nếu có yêu cầu xóa log của RFID cũ
        if clean_rfid:
            while True:
                pos = self.txt_log.search(clean_rfid, "1.0", tk.END)
                if not pos:
                    break
                line_start = f"{pos} linestart"
                line_end = f"{pos} lineend + 1c" 
                self.txt_log.delete(line_start, line_end)

        self.txt_log.insert("1.0", f"[{t}] {message}\n", tag) 
        self.txt_log.config(state=tk.DISABLED)

    #  HÀM GHI CẢNH BÁO RIÊNG BIỆT 
    def _add_warning(self, message):
        t = datetime.now().strftime("%H:%M:%S")
        self.list_warning.insert(0, f"[{t}] {message}")
        if self.list_warning.size() > 50:
            self.list_warning.delete(50, tk.END)

    # GỬI LỆNH THỦ CÔNG 
    def _send_manual_cmd(self, cmd, description="THỰC HIỆN LỆNH"):
        self.show_alert(f"ĐANG {description} (THỦ CÔNG)...", False)
        if self.rfid and self.rfid.is_connected and self.rfid.ser:
            try:
                cmd_str = f"{cmd}\n"
                self.rfid.ser.write(cmd_str.encode())
                print(f"[MANUAL] Đã gửi: {cmd}")
                self._log_system(f"THỦ CÔNG: {cmd}", "INFO")
            except Exception as e:
                self.show_alert(f"LỖI GỬI LỆNH: {e}", True)
        else:
            self.show_alert("LỖI: KHÔNG TÌM THẤY CỔNG COM!", True)

    def show_alert(self, message, is_error=True):
        if message == self.last_alert_msg_stored:
            return 
        self.last_alert_msg_stored = message 
        
        color = "#FF4500" if is_error else "#32CD32"
        self.frame_alert.config(bg=color)
        self.lbl_alert.config(bg=color, text=message)
        
        if is_error:
            # Chỉ ghi vào bảng Cảnh báo
            self._add_warning(message) 

    def _health_check_loop(self):
        if not self.running: return
        errors = []
        if not self.cap_in.isOpened(): errors.append("MẤT CAM VÀO")
        if not self.cap_out.isOpened(): errors.append("MẤT CAM RA")
        if not self.rfid or not self.rfid.is_connected: errors.append("MẤT RFID")
        
        if errors:
            msg = " | ".join(errors)
            self.show_alert(f"HỆ THỐNG CHƯA SẴN SÀNG: {msg}", True)
        else:
            current_text = self.alert_msg.get()
            if "HỆ THỐNG CHƯA SẴN SÀNG" in current_text or "MẤT" in current_text:
                 self.show_alert("HỆ THỐNG SẴN SÀNG", False)
        
        self.window.after(3000, self._health_check_loop)

    def _ocr_worker(self, img_crop, side):
        lock = self.ocr_lock_in if side == "IN" else self.ocr_lock_out
        busy_attr = 'ocr_busy_in' if side == "IN" else 'ocr_busy_out'
        with lock: setattr(self, busy_attr, True)
        try:
            processed = preprocess_plate(img_crop)
            h, w = processed.shape
            candidate = None
            if w / h < 2.5: # Biển vuông
                split_point = int(h * 0.5)
                top_img, bot_img = processed[:split_point+3, :], processed[split_point-3:, :]
                res_top = self.reader.readtext(top_img, detail=0, allowlist='0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ')
                res_bot = self.reader.readtext(bot_img, detail=0, allowlist='0123456789.')
                txt_top = smart_correction("".join(res_top), is_top_line=True)
                txt_bot = smart_correction("".join(res_bot).replace('.', ''), is_top_line=False)
                if len(txt_top) >= 2 and len(txt_bot) >= 4: candidate = f"{txt_top}-{txt_bot}"
            else: # Biển dài
                res = self.reader.readtext(processed, detail=0, allowlist='0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ-.')
                candidate = smart_correction("".join(res), True)

            if candidate:
                clean_plate = candidate.replace("-", "").replace(".", "")
                if 6 <= len(clean_plate) <= 10:
                    if side == "IN":
                        self.last_plate_in = candidate
                        self.last_plate_in_time = datetime.now()
                        sys.stdout.write(f"\r[SCAN IN] >>> {candidate}   ")
                        sys.stdout.flush()
                    else:
                        self.last_plate_out = candidate
                        self.last_plate_out_time = datetime.now()
                        sys.stdout.write(f"\r[SCAN OUT] >>> {candidate}   ")
                        sys.stdout.flush()
        except Exception as e: print(f"Lỗi OCR: {e}")
        finally:
            with lock: setattr(self, busy_attr, False)

    def _camera_loop(self):
        if not self.running: return
        # IN
        if self.cap_in.isOpened():
            ret, frame = self.cap_in.read()
            if ret:
                self.frame_id_in += 1
                if self.yolo and self.frame_id_in % OCR_INTERVAL == 0 and not self.ocr_busy_in:
                    results = self.yolo(frame, conf=CONF_THRESHOLD, verbose=False)
                    for r in results:
                        for box in r.boxes:
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            plate_img = frame[y1:y2, x1:x2]
                            threading.Thread(target=self._ocr_worker, args=(plate_img, "IN"), daemon=True).start()
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                            break
                img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, (DISPLAY_W, DISPLAY_H))
                photo = ImageTk.PhotoImage(image=Image.fromarray(img))
                self.lbl_video_in.config(image=photo); self.lbl_video_in.image = photo
        # OUT
        if self.cap_out.isOpened():
            ret, frame = self.cap_out.read()
            if ret:
                self.frame_id_out += 1
                if self.yolo and self.frame_id_out % OCR_INTERVAL == 0 and not self.ocr_busy_out:
                    results = self.yolo(frame, conf=CONF_THRESHOLD, verbose=False)
                    for r in results:
                        for box in r.boxes:
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            plate_img = frame[y1:y2, x1:x2]
                            threading.Thread(target=self._ocr_worker, args=(plate_img, "OUT"), daemon=True).start()
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                            break
                img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, (DISPLAY_W, DISPLAY_H))
                photo = ImageTk.PhotoImage(image=Image.fromarray(img))
                self.lbl_video_out.config(image=photo); self.lbl_video_out.image = photo
        self.window.after(30, self._camera_loop)

    def _finalize_in(self, rfid, plate):
        now = datetime.now()
        
        #  XỬ LÝ TRÙNG ID 
        old_plate_found = None
        for p, info in self.parking_db.items():
            if info['rfid'] == rfid:
                old_plate_found = p
                break
        
        if old_plate_found:
            del self.parking_db[old_plate_found]
        
        if plate in self.parking_db:
             self.show_alert(f"CẢNH BÁO: XE {plate} ĐÃ CÓ TRONG BÃI!", True)
             return

        if len(self.parking_db) >= MAX_PARKING_SIZE:
             self.show_alert(f"BÁO ĐẦY: HẾT CHỖ ĐỖ XE!", True)
             return

        self.parking_db[plate] = {'rfid': rfid, 'time': now}
        self.show_alert(f"MỜI XE {plate} VÀO", False)
        
        self._log_system(f"XE VÀO: {plate} (RFID: {rfid})", "IN", clean_rfid=rfid)
        
        # THAY ĐỔI LỆNH TỰ ĐỘNG
        # Gửi AUTO_OPEN_IN để ESP32 biết là tự động (sẽ tự đóng sau 2s)
        if self.rfid and self.rfid.ser: self.rfid.ser.write(b"AUTO_OPEN_IN\n")
        self._update_gui_in(rfid, plate)

    def _update_gui_in(self, rfid, plate):
        self.ln1_in.set(f"RFID: {rfid}")
        l1, l2 = split_plate_string(plate)
        self.ln2_in.set(f"{l1}\n{l2}")
        self._refresh_listbox()
        self.lbl_count.config(text=f"Xe: {len(self.parking_db)}/{MAX_PARKING_SIZE}")

    def _refresh_listbox(self):
        self.list_parking.delete(0, tk.END)
        for p, d in self.parking_db.items(): self.list_parking.insert(tk.END, f"{p} - {d['time'].strftime('%H:%M')}")

    def _wait_ocr_in(self, rfid, timeout=2.0):
        start = time.time(); start_plate = self.last_plate_in
        while time.time() - start < timeout:
            if self.last_plate_in and self.last_plate_in != start_plate:
                self.window.after(0, lambda: self._finalize_in(rfid, self.last_plate_in))
                return
            time.sleep(0.1)
        if self.last_plate_in: self.window.after(0, lambda: self._finalize_in(rfid, self.last_plate_in))
        else: self.show_alert("LỖI: KHÔNG ĐỌC ĐƯỢC BIỂN SỐ!", True)

    def handle_rfid(self, data):
        line = data.strip().upper()
        if "IN_TRIGGER" in line: self.last_in_trigger_time = datetime.now(); return
        if line.startswith("IN:"):
            rfid = line.split(":")[1].strip()
            allow = False
            if self.last_in_trigger_time and (datetime.now() - self.last_in_trigger_time).total_seconds() < 5: allow = True
            else: allow = True 
            if allow: self.last_rfid_in = rfid; threading.Thread(target=self._wait_ocr_in, args=(rfid,), daemon=True).start()
        elif line.startswith("OUT:"):
            rfid = line.split(":")[1].strip(); plate_found = None
            for p, info in self.parking_db.items():
                if info['rfid'] == rfid: plate_found = p; break
            if plate_found:
                self.show_alert(f"MỜI XE {plate_found} RA", False)
                
                self._log_system(f"XE RA: {plate_found} (RFID: {rfid})", "OUT", clean_rfid=rfid)
                
                #  THAY ĐỔI LỆNH TỰ ĐỘNG 
                # Gửi AUTO_OPEN_OUT để ESP32 biết là tự động (sẽ tự đóng sau 2s)
                if self.rfid.ser: self.rfid.ser.write(b"AUTO_OPEN_OUT\n")
                del self.parking_db[plate_found]
                self.window.after(0, lambda: self._gui_out(rfid, plate_found))
            else: self.show_alert(f"THẺ {rfid} KHÔNG HỢP LỆ!", True)
    
    def _gui_out(self, rfid, plate):
        self.ln1_out.set(f"RFID: {rfid}"); l1, l2 = split_plate_string(plate); self.ln2_out.set(f"{l1}\n{l2}")
        self._refresh_listbox(); self.lbl_count.config(text=f"Xe: {len(self.parking_db)}/{MAX_PARKING_SIZE}")

    def _on_close(self):
        self.running = False
        if self.cap_in: self.cap_in.release()
        if self.cap_out: self.cap_out.release()
        if self.rfid: self.rfid.close()
        self.window.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = ParkingApp(root)
    root.protocol("WM_DELETE_WINDOW", app._on_close)
    root.mainloop()