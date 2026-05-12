import os
from ultralytics import YOLO

def main():
    # 1. Khởi tạo mô hình YOLOv8 nhỏ gọn (nano) để chạy nhanh trên cả máy tính yếu
    # Nếu bạn có máy tính mạnh, có thể thay đổi thành 'yolov8m.pt' hoặc 'yolov8x.pt'
    model = YOLO('yolov8n.pt')
    
    # 2. Lấy đường dẫn tuyệt đối đến file data.yaml
    # Do file data.yaml chứa thông tin về tập dữ liệu
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_yaml_path = os.path.join(current_dir, 'data', 'Canso.v1i.yolov8', 'data.yaml')
    
    if not os.path.exists(data_yaml_path):
        print(f"Lỗi: Không tìm thấy file dữ liệu tại {data_yaml_path}")
        print("Vui lòng đảm bảo bạn đã giải nén đúng thư mục data từ Roboflow.")
        return

    print("Bắt đầu quá trình huấn luyện (Training)...")
    
    # 3. Tiến hành huấn luyện mô hình
    # - data: đường dẫn tới file cấu hình của dataset
    # - epochs: Số vòng lặp huấn luyện (bạn có thể tăng lên 50 hoặc 100 để mô hình chính xác hơn)
    # - imgsz: Kích thước hình ảnh đưa vào mô hình (thường là 640)
    # - batch: Số lượng ảnh đưa vào một lần (tùy thuộc vào dung lượng RAM/VRAM của máy)
    results = model.train(
        data=data_yaml_path,
        epochs=50,  # Nên tăng lên 100 nếu cần độ chính xác cao hơn
        imgsz=640,
        batch=8,
        name='lon_nuoc_model' # Tên thư mục lưu kết quả (sẽ nằm trong runs/detect/lon_nuoc_model)
    )
    
    print("Huấn luyện thành công. Trọng số mô hình được lưu trong thư mục: runs/detect/lon_nuoc_model/weights/best.pt")

if __name__ == '__main__':
    main()
