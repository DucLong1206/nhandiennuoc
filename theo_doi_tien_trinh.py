import time
import os

results_file = "runs/detect/lon_nuoc_model2/results.csv"
total_epochs = 50

print("Đang theo dõi tiến trình huấn luyện mô hình Canso (lon_nuoc_model2)...")
print(f"File log: {results_file}")
print("-" * 50)

last_epoch = 0

while True:
    if not os.path.exists(results_file):
        print("Chưa tìm thấy file kết quả. Vui lòng đợi mô hình khởi tạo...")
        time.sleep(5)
        continue

    try:
        with open(results_file, 'r') as f:
            lines = f.readlines()
            
        # Bỏ qua dòng tiêu đề (header)
        if len(lines) > 1:
            # Lấy dòng cuối cùng có chứa dữ liệu
            last_line = lines[-1].strip()
            if last_line:
                # Cột đầu tiên (index 0) là Epoch, phải loại bỏ khoảng trắng dư thừa
                columns = [c.strip() for c in last_line.split(',')]
                current_epoch = int(columns[0])
                
                if current_epoch > last_epoch:
                    progress = (current_epoch / total_epochs) * 100
                    print(f"[*] Đã hoàn thành Epoch {current_epoch}/{total_epochs} ({progress:.1f}%)")
                    last_epoch = current_epoch
                
                if current_epoch >= total_epochs:
                    print("-" * 50)
                    print(" HOÀN TẤT! Mô hình đã train xong toàn bộ 50 epochs.")
                    print(" File trọng số mới đã sẵn sàng tại: runs/detect/lon_nuoc_model2/weights/best.pt")
                    break
    except Exception as e:
        pass # Tránh lỗi do xung đột khi file đang được ghi
        
    # Chờ 10 giây rồi kiểm tra lại (vì mỗi epoch chạy mất khá nhiều phút)
    time.sleep(10)
