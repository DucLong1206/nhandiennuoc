import argparse
import cv2
import os
from ultralytics import YOLO

# Dictionary lưu số lượng đếm
counts = {
    'total': 0,
    'by_class': {},
    'defective': 0 # Lưu số lượng lon bị lỗi (móp méo, mở)
}

# Tập hợp các ID (track_id) đã được đếm, để tránh đếm 1 lon nhiều lần
counted_ids = set()
track_defect_types = {} # Lưu trạng thái lỗi vật lý: {track_id: True/False}

# Bộ nhớ (Memory) cho Tracking
track_labels = {} # Lưu tên loại lon: {track_id: "Tên lon"}
track_history = {} # Lưu tọa độ X cũ: {track_id: center_x_old}

# Vị trí đường đếm trên băng chuyền (tỷ lệ dọc theo chiều ngang khung hình)
# 0.8 có nghĩa là vạch đếm nằm ở 80% chiều rộng (gần cuối bên phải màn hình)
COUNTING_LINE_X_RATIO = 0.8 

def is_overlap(box_grocery, box_defect):
    """
    Kiểm tra xem box_defect có nằm trong hoặc đè lên box_grocery hay không.
    box định dạng [x1, y1, x2, y2]
    Sử dụng logic: hai hình chữ nhật giao nhau.
    """
    x1_g, y1_g, x2_g, y2_g = box_grocery
    x1_d, y1_d, x2_d, y2_d = box_defect

    # Tính tọa độ phần giao nhau
    x_left = max(x1_g, x1_d)
    y_top = max(y1_g, y1_d)
    x_right = min(x2_g, x2_d)
    y_bottom = min(y2_g, y2_d)

    if x_right < x_left or y_bottom < y_top:
        return False
    
    intersection_area = (x_right - x_left) * (y_bottom - y_top)
    defect_area = (x2_d - x1_d) * (y2_d - y1_d)
    
    # Nếu phần giao nhau chiếm hơn 50% diện tích của defect_box thì coi là lỗi thuộc về lon này
    if defect_area == 0: return False
    if intersection_area / defect_area > 0.5:
        return True
    return False

def check_grocery_type(defect_box, results_grocery, class_names_grocery):
    """
    Kiểm tra xem defect_box (lon nước) này có được mô hình Grocery nhận diện là loại nào không.
    Trả về (Tên loại nước, True/False) - True nếu tìm thấy, False nếu không tìm thấy (là lon lạ)
    """
    if len(results_grocery[0].boxes) == 0:
        return ("Unknown", False)
    
    boxes = results_grocery[0].boxes.xyxy.cpu().tolist()
    class_ids = results_grocery[0].boxes.cls.int().cpu().tolist()
    
    for g_box, g_cls_id in zip(boxes, class_ids):
        # Nếu box của grocery đè lên box của defect thì có nghĩa là chung 1 lon
        if is_overlap(g_box, defect_box):
            return (class_names_grocery[g_cls_id], True)
            
    return ("Unknown", False)

def process_frame(frame, model_grocery, class_names_grocery, model_defect, class_names_defect):
    global counts, counted_ids, track_defect_types, track_labels, track_history

    # Sửa lỗi crash khi nạp ảnh có 4 kênh màu (PNG transparent)
    if frame.shape[2] == 4:
        frame = frame[:, :, :3]

    h, w = frame.shape[:2]
    line_x = int(w * COUNTING_LINE_X_RATIO)

    # 1. Chạy model_grocery để quét xem có các loại lon quen thuộc không (Predict)
    results_grocery = model_grocery.predict(frame, conf=0.5, verbose=False)

    # 2. Chạy model_defect với Tracking (Mô hình này sẽ bắt TẤT CẢ các hộp/lon đi qua)
    results_defect = model_defect.track(frame, persist=True, conf=0.5, verbose=False)

    # BÂY GIỜ MỚI VẼ VẠCH ĐẾM LÊN MÀN HÌNH (Sau khi AI đã quét xong frame gốc)
    cv2.line(frame, (line_x, 0), (line_x, h), (0, 255, 255), 2)
    cv2.putText(frame, "Conveyor Belt Line", (line_x - 150, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    if results_defect[0].boxes.id is not None:
        boxes = results_defect[0].boxes.xyxy.cpu().tolist()
        track_ids = results_defect[0].boxes.id.int().cpu().tolist()
        class_ids = results_defect[0].boxes.cls.int().cpu().tolist()

        for box, track_id, class_id in zip(boxes, track_ids, class_ids):
            x1, y1, x2, y2 = map(int, box)
            d_cls_name = class_names_defect[class_id]

            # BỘ NHỚ NHẬN DIỆN:
            if track_id not in track_labels:
                track_labels[track_id] = "Unknown"

            # Quét xem hiện tại có nhận diện được loại nước không
            grocery_name, is_known = check_grocery_type(box, results_grocery, class_names_grocery)
            
            # Nếu nhận diện được, lưu vĩnh viễn vào bộ nhớ
            if is_known:
                track_labels[track_id] = grocery_name

            # Lấy tên cuối cùng từ bộ nhớ
            final_grocery_name = track_labels[track_id]
            is_finally_known = (final_grocery_name != "Unknown")

            # BỘ NHỚ LỖI VẬT LÝ: Nếu thấy móp méo, lưu lại vĩnh viễn
            defect_classes = ['Deformation', 'Deformation-Open-Can', 'Open-can']
            if d_cls_name in defect_classes:
                track_defect_types[track_id] = True

            # Xác định màu sắc khung: Đỏ nếu là Lỗi (Móp méo HOẶC Lạ), Xanh lá nếu bình thường
            has_physical_defect = track_defect_types.get(track_id, False)
            is_defective = has_physical_defect or not is_finally_known

            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)

            # THUẬT TOÁN ĐẾM VẠCH THEO CHIỀU DỌC (Trái sang phải hoặc Phải sang trái)
            if track_id not in track_history:
                track_history[track_id] = center_x
            prev_x = track_history[track_id]

            # Nếu khung hình trước ở bên trái vạch, khung hình này ở bên phải vạch -> đã đi qua
            crossed_line = (prev_x <= line_x and center_x > line_x) or (prev_x >= line_x and center_x < line_x)
            if crossed_line:
                if track_id not in counted_ids:
                    counted_ids.add(track_id)
                    counts['total'] += 1

            track_history[track_id] = center_x

            # Vẽ bounding box
            color = (0, 0, 255) if is_defective else (0, 255, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.circle(frame, (center_x, center_y), 5, (0, 255, 255), -1)
            
            # Hiển thị tên
            display_name = final_grocery_name if is_finally_known else "Unknown"
            if has_physical_defect:
                display_name += f" (Defect)"
                
            cv2.putText(frame, f"{display_name} ID:{track_id}", (x1, max(y1 - 10, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # TỰ ĐỘNG CẬP NHẬT (SELF-CORRECTING) BẢNG THỐNG KÊ (Chỉ chốt những lon ĐÃ QUA VẠCH)
    counts['by_class'] = {}
    counts['defective'] = 0
    
    for tid in counted_ids:
        label = track_labels.get(tid, "Unknown")
        has_phys_defect = track_defect_types.get(tid, False)
        
        # Nếu là móp méo hoặc lon lạ -> Tính là lỗi
        if has_phys_defect or label == "Unknown":
            counts['defective'] += 1
            
        # Thống kê tên loại
        display_label = label if label != "Unknown" else "Unknown (Lạ)"
        if display_label not in counts['by_class']:
            counts['by_class'][display_label] = 0
        counts['by_class'][display_label] += 1

    # Hiển thị bảng thống kê lên màn hình
    y_offset = 30
    cv2.putText(frame, f"Total counted: {counts['total']}", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
    y_offset += 30
    cv2.putText(frame, f"Defective (Errors/Unknown): {counts['defective']}", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    
    for cls_name, count in counts['by_class'].items():
        y_offset += 30
        cv2.putText(frame, f"{cls_name}: {count}", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

    return frame

def main():
    parser = argparse.ArgumentParser(description="Nhận diện và đếm lon trên băng chuyền")
    parser.add_argument('--source', type=str, required=True, help="Nguồn video: có thể là 0 (webcam), đường dẫn video, hoặc hình ảnh")
    parser.add_argument('--weights_grocery', type=str, default="runs/detect/lon_nuoc_model/weights/best.pt", help="Model nhận diện loại lon")
    parser.add_argument('--weights_defect', type=str, default="runs/detect/lon_nuoc_model2/weights/best.pt", help="Model nhận diện lỗi móp méo/mở nắp")
    args = parser.parse_args()

    # Load model Grocery
    if not os.path.exists(args.weights_grocery):
        print(f"Cảnh báo: Không tìm thấy model grocery tại {args.weights_grocery}. Sẽ sử dụng yolov8n.pt.")
        model_grocery = YOLO('yolov8n.pt')
    else:
        model_grocery = YOLO(args.weights_grocery)
        
    # Load model Defect
    if not os.path.exists(args.weights_defect):
        print(f"Cảnh báo: Không tìm thấy model defect tại {args.weights_defect}. Sẽ sử dụng yolov8n.pt để chạy tạm.")
        model_defect = YOLO('yolov8n.pt')
    else:
        model_defect = YOLO(args.weights_defect)
    
    class_names_grocery = model_grocery.names
    class_names_defect = model_defect.names

    source = args.source
    if source == '0':
        source = 0

    cap = cv2.VideoCapture(source)
    
    if not cap.isOpened():
        print(f"Lỗi: Không thể mở nguồn dữ liệu: {args.source}")
        return

    print("Nhấn phím 'q' trên cửa sổ hiển thị để thoát chương trình.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Đã hết video hoặc không thể đọc từ webcam/ảnh.")
            if isinstance(source, str) and (source.endswith('.jpg') or source.endswith('.png')):
                cv2.waitKey(0)
            break

        # Xử lý frame bằng cả 2 mô hình
        processed_frame = process_frame(frame, model_grocery, class_names_grocery, model_defect, class_names_defect)

        cv2.imshow("Can Counter System (Dual Model)", processed_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("\n--- BÁO CÁO TỔNG KẾT ---")
    print(f"Tổng số lon đã đếm: {counts['total']}")
    print(f"Số lon bị lỗi: {counts['defective']}")
    for k, v in counts['by_class'].items():
        print(f" - {k}: {v}")

    # Xuất ra file Excel (.csv với chuẩn UTF-8 BOM để Excel đọc tiếng Việt không bị lỗi)
    import csv
    csv_file = 'bao_cao_dem_lon.csv'
    try:
        with open(csv_file, mode='w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow(['Loại lon', 'Số lượng'])
            writer.writerow(['Tổng số lon', counts['total']])
            writer.writerow(['Số lon bị lỗi', counts['defective']])
            for k, v in counts['by_class'].items():
                writer.writerow([k, v])
        print(f"\n[+] Đã xuất báo cáo ra file Excel thành công: {csv_file}")
    except Exception as e:
        print("\n[-] Lỗi khi xuất file Excel:", e)

if __name__ == '__main__':
    main()
