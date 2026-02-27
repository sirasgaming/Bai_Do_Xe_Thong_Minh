import cv2
import numpy as np
from ultralytics import YOLO
from easyocr import Reader
from collections import Counter
from datetime import datetime
import sys
import warnings

# ================= 0. TẮT CẢNH BÁO =================
warnings.filterwarnings("ignore")

# ================= CẤU HÌNH =================
# SỬA LẠI ĐƯỜNG DẪN CỦA BẠN
MODEL_PATH = r'D:\xu_li_anh_bien_so\test\AI_BienSoXe\runs\detect\train_400_images\weights\best.pt'
CONF_THRESHOLD = 0.5  # Tăng lên 0.5 để chắc chắn là biển số mới đọc

# ================= MÀU SẮC TERMINAL =================
class Colors:
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    RESET = '\033[0m'

# ================= 1. LOGIC SỬA LỖI (CẬP NHẬT) =================
def smart_correction(text, is_top_line=False):
    # Xóa nhiễu cơ bản
    text = text.upper().replace('-', '').replace('.', '').replace(',', '').replace(' ', '')
    text_list = list(text)
    
    # Mapping các lỗi hay gặp
    dict_char_to_num = {'O': '0', 'Q': '0', 'D': '0', 'Z': '2', 'B': '8', 'S': '5', 'G': '6', 'I': '1', 'L': '1', 'A': '4'}
    dict_num_to_char = {'0': 'O', '2': 'Z', '8': 'B', '5': 'S', '6': 'G', '1': 'I', '4': 'A'}
    
    if is_top_line:
        # DÒNG TRÊN (VD: 61A, 30G)
        # 2 ký tự đầu ép thành SỐ
        for i in range(min(len(text), 2)):
            if text_list[i] in dict_char_to_num:
                text_list[i] = dict_char_to_num[text_list[i]]
        
        # Ký tự thứ 3 ép thành CHỮ (Sửa lỗi 306 -> 30G, 30S -> 30G nếu cần)
        if len(text) >= 3:
            char_3 = text_list[2]
            if char_3 in dict_num_to_char:
                text_list[2] = dict_num_to_char[char_3]
            # Đặc biệt: Nếu đọc ra S ở vị trí thứ 3 (biển Hà Nội hay bị nhầm G thành S) -> Sửa thành G
            if char_3 == 'S' or char_3 == '5':
                 text_list[2] = 'G' 
    else:
        # DÒNG DƯỚI (VD: 92903)
        # Ép tất cả thành SỐ
        for i in range(len(text)):
            if text_list[i] in dict_char_to_num:
                text_list[i] = dict_char_to_num[text_list[i]]

    return "".join(text_list)

# ================= 2. XỬ LÝ ẢNH ĐƠN GIẢN (FIX LỖI VỠ CHỮ) =================
def preprocess_plate(img):
    # 1. Resize vừa phải (Zoom to quá sẽ bị vỡ hạt khi webcam mờ)
    h, w = img.shape[:2]
    img = cv2.resize(img, (w*2, h*2), interpolation=cv2.INTER_CUBIC)
    
    # 2. Chuyển xám
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 3. Làm mờ nhẹ để liền nét (Dùng GaussianBlur nhẹ)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # 4. Threshold thông minh (Thay đổi tham số để không ăn mất chữ)
    # BlockSize=19 (vừa phải), C=5 (Thấp xuống để giữ lại nhiều nét đen hơn)
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY, 19, 5)
    
    # 5. Dùng Erode để làm ĐẬM chữ (Chữ đen trên nền trắng)
    # Erode vùng trắng = Mở rộng vùng đen
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    binary = cv2.erode(binary, kernel, iterations=1) 

    # Thêm viền trắng để OCR không bị lỗi mép
    binary = cv2.copyMakeBorder(binary, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=255)
    
    return binary

# ================= CHƯƠNG TRÌNH CHÍNH =================
def main():
    print(f"{Colors.YELLOW}⏳ Đang khởi động AI (Chế độ: Tốc độ cao)...{Colors.RESET}")
    
    try:
        model = YOLO(MODEL_PATH)
    except Exception as e:
        print(f"{Colors.RED}❌ Lỗi Model: {e}{Colors.RESET}")
        return

    reader = Reader(['en'], gpu=False) # GPU=False nếu máy yếu
    cap = cv2.VideoCapture(0)
    
    # Tắt chế độ chỉnh sáng thủ công, để Auto cho Webcam tự thích nghi
    # Hoặc chỉnh nhẹ nếu quá chói
    cap.set(cv2.CAP_PROP_EXPOSURE, -4.0) 

    text_buffer = []
    last_plate = ""
    
    print("-" * 50)
    print(f"{Colors.GREEN}✅ SẴN SÀNG! ĐÃ TẮT WARPING ĐỂ TĂNG TỐC ĐỘ.{Colors.RESET}")
    print("-" * 50)

    while True:
        ret, frame = cap.read()
        if not ret: break

        # 1. Detect YOLO
        results = model(frame, conf=CONF_THRESHOLD, verbose=False)
        debug_img = None
        detected_text = None

        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                
                # Crop ảnh theo khung YOLO (Cộng thêm 5px padding để không cắt sát quá)
                h_img, w_img = frame.shape[:2]
                img_crop = frame[max(0, y1-5):min(h_img, y2+5), max(0, x1-5):min(w_img, x2+5)]
                
                if img_crop.size == 0: continue

                # Vẽ khung xanh lên màn hình chính
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # 2. Xử lý ảnh (Code mới nhẹ hơn)
                processed = preprocess_plate(img_crop)
                debug_img = processed

                # 3. Chia dòng & Đọc
                h, w = processed.shape
                ratio = w / h
                raw_text = ""

                try:
                    if ratio < 2.8: # BIỂN VUÔNG
                        split_point = int(h * 0.52) # Cắt ở khoảng giữa
                        top_img = processed[:split_point, :]
                        bot_img = processed[split_point:, :]

                        # Dòng trên: Đọc chữ + số
                        res_top = reader.readtext(top_img, detail=0, allowlist='0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ')
                        txt_top = smart_correction("".join(res_top), is_top_line=True)

                        # Dòng dưới: Chỉ đọc số (Cho phép dấu chấm để ko nhầm)
                        res_bot = reader.readtext(bot_img, detail=0, allowlist='0123456789.')
                        txt_bot = "".join(res_bot).replace('.', '').replace(' ', '')
                        txt_bot = smart_correction(txt_bot, is_top_line=False)

                        if len(txt_top) >= 2 and len(txt_bot) >= 4:
                            raw_text = f"{txt_top}-{txt_bot}"
                    
                    else: # BIỂN DÀI
                        res = reader.readtext(processed, detail=0, allowlist='0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ-.')
                        txt = "".join(res)
                        raw_text = smart_correction(txt, is_top_line=True)

                    if len(raw_text) > 5:
                        detected_text = raw_text

                except: pass

        # === HIỂN THỊ ===
        if detected_text:
            text_buffer.append(detected_text)
            if len(text_buffer) > 10: text_buffer.pop(0)

            most_common = Counter(text_buffer).most_common(1)
            winner, count = most_common[0]

            sys.stdout.write(f"\r{Colors.YELLOW}SCAN: {detected_text} | Vote: {count}/10{Colors.RESET}   ")
            sys.stdout.flush()

            if count >= 5: # Giảm vote xuống 5 cho nhạy
                if winner != last_plate:
                    print(f"\n{Colors.GREEN}>>> KẾT QUẢ: {winner} [{datetime.now().strftime('%H:%M:%S')}]{Colors.RESET}")
                    last_plate = winner
                
                # Hiện kết quả lên màn hình
                cv2.rectangle(frame, (0, 0), (400, 50), (0,0,0), -1)
                cv2.putText(frame, winner, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)
        else:
             if text_buffer: text_buffer.pop(0)

        cv2.imshow("CAMERA", frame)
        if debug_img is not None:
            cv2.imshow("DEBUG", debug_img)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()