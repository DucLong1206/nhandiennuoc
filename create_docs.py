from docx import Document

def create_intro():
    doc = Document()
    doc.add_heading('Giới Thiệu Dự Án: Nhận Diện và Đếm Lon Trên Băng Chuyền', 0)
    
    doc.add_heading('1. Mục Tiêu Dự Án', level=1)
    doc.add_paragraph('Dự án này được xây dựng nhằm mục đích tự động hóa quá trình đếm và phân loại các lon nước (hoặc chai/lọ) chạy trên băng chuyền sản xuất. Hệ thống sử dụng Trí Tuệ Nhân Tạo (AI) để phân tích hình ảnh và đưa ra kết quả theo thời gian thực.')

    doc.add_heading('2. Công Nghệ Sử Dụng', level=1)
    doc.add_paragraph('- Ngôn ngữ lập trình: Python')
    doc.add_paragraph('- Thư viện xử lý ảnh: OpenCV (cv2)')
    doc.add_paragraph('- Mô hình AI: YOLOv8 (phiên bản nano) từ thư viện Ultralytics. Đây là một trong những mô hình phát hiện đối tượng (Object Detection) nhanh và chính xác nhất hiện nay, phù hợp chạy trên cả máy tính không có Card Đồ Họa (GPU) rời.')
    doc.add_paragraph('- Tracker: Tích hợp công nghệ Tracking để theo dõi từng lon nước đi qua, gán ID duy nhất nhằm chống đếm trùng (double-counting).')

    doc.add_heading('3. Đầu Vào và Đầu Ra', level=1)
    doc.add_paragraph('Đầu vào: Hỗ trợ 3 nguồn bao gồm:')
    doc.add_paragraph('  + Ảnh tĩnh (Image)')
    doc.add_paragraph('  + Video quay sẵn (MP4, AVI...)')
    doc.add_paragraph('  + Webcam trực tiếp')
    doc.add_paragraph('Đầu ra: Hiển thị khung hình có vẽ khung chữ nhật (bounding box) quanh các lon, tên loại lon, số thứ tự (ID). Đồng thời trên màn hình có bộ đếm tổng thể, đếm số lượng cho từng loại, và số lượng lon bị lỗi.')
    
    doc.save('1_GioiThieuDuAn.docx')
    print("Đã tạo file 1_GioiThieuDuAn.docx")


def create_improvements():
    doc = Document()
    doc.add_heading('Hướng Cải Tiến và Phần Chưa Làm Được', 0)
    
    doc.add_heading('1. Phần Chưa Hoàn Thiện: Nhận Diện Lon Móp Méo / Bị Mở', level=1)
    p = doc.add_paragraph('Trong yêu cầu dự án, hệ thống cần phát hiện được các lon bị lỗi (móp méo, mở nắp) và phân loại chúng vào danh sách "Lỗi". Tuy nhiên, ')
    p.add_run('với tập dữ liệu (Dataset) GroceryNewFinal.v1i.yolov8 tải về từ Roboflow, chỉ có 5 nhãn là các loại chai/lon bình thường (Trứng, Coca 150ml, Coca 330ml, Sprite...).').bold = True
    
    doc.add_paragraph('Hệ quả: Mô hình AI được đào tạo dựa trên dữ liệu này sẽ không hề biết "lon móp méo" hay "lon bị mở nắp" trông như thế nào. Trí tuệ nhân tạo chỉ học những gì được con người dạy (gắn nhãn).')
    doc.add_paragraph('Giải pháp trong code hiện tại: Hệ thống đã được thiết kế sẵn hàm `check_is_defective()`. Trong file main.py, có một luồng sẽ kiểm tra lon lỗi. Tạm thời luồng này đang trả về False (không lỗi). Khi có AI nhận diện lỗi, chỉ cần cắm vào hàm này là hệ thống hoạt động.')

    doc.add_heading('2. Hướng Cải Tiến Trong Tương Lai', level=1)
    doc.add_paragraph('Để hoàn thiện hệ thống, chúng ta cần thực hiện các bước nâng cấp sau:')
    doc.add_paragraph('- Thu thập dữ liệu lỗi: Cần thu thập thêm ít nhất 200-500 hình ảnh của các lon nước bị móp méo, thủng, hoặc bật nắp trên băng chuyền.')
    doc.add_paragraph('- Gắn nhãn bổ sung: Sử dụng công cụ như Roboflow, CVAT để khoanh vùng và gắn nhãn "defective" (hoặc "mop_meo", "mo_nap") cho các hình ảnh này.')
    doc.add_paragraph('- Huấn luyện lại (Retrain): Chạy lại file `train.py` với bộ dữ liệu mới đã có nhãn lỗi. Lúc đó mô hình sẽ nhận diện được lỗi.')
    doc.add_paragraph('- Cải thiện Tracking: Tùy chỉnh góc độ đặt camera (nên đặt từ trên chỉa thẳng xuống băng chuyền hoặc góc nghiêng 45 độ) để hệ thống đếm vạch (Counting line) chính xác nhất, không bị che khuất.')

    doc.save('2_HuongCaiTien_ChuaLamDuoc.docx')
    print("Đã tạo file 2_HuongCaiTien_ChuaLamDuoc.docx")


def create_how_to_run():
    doc = Document()
    doc.add_heading('Hướng Dẫn Chạy Dự Án', 0)
    
    doc.add_heading('Bước 1: Cài đặt thư viện', level=1)
    doc.add_paragraph('Để chạy được dự án, bạn cần cài đặt môi trường Python (phiên bản 3.8 đến 3.11). Sau đó mở Terminal / Command Prompt và chạy lệnh sau:')
    doc.add_paragraph('pip install ultralytics opencv-python', style='Intense Quote')
    
    doc.add_heading('Bước 2: Huấn Luyện Mô Hình (Training)', level=1)
    doc.add_paragraph('Vì bạn đã có sẵn tập dữ liệu trong thư mục data/, hãy chạy lệnh sau để dạy cho AI nhận biết các loại lon:')
    doc.add_paragraph('python train.py', style='Intense Quote')
    doc.add_paragraph('Lưu ý: Quá trình này có thể mất từ vài phút đến vài giờ tùy cấu hình máy. Sau khi chạy xong, mô hình tốt nhất sẽ được lưu tại thư mục: runs/detect/lon_nuoc_model/weights/best.pt')

    doc.add_heading('Bước 3: Chạy Nhận Diện và Đếm Lon (Inference)', level=1)
    doc.add_paragraph('Hệ thống hỗ trợ 3 cách chạy khác nhau:')
    
    doc.add_paragraph('A. Chạy bằng Webcam (Nhập 0):')
    doc.add_paragraph('python main.py --source 0', style='Intense Quote')
    
    doc.add_paragraph('B. Chạy bằng Video (Đường dẫn tới file video):')
    doc.add_paragraph('python main.py --source video_bang_chuyen.mp4', style='Intense Quote')
    
    doc.add_paragraph('C. Chạy bằng Ảnh tĩnh:')
    doc.add_paragraph('python main.py --source anh_test.jpg', style='Intense Quote')
    
    doc.add_paragraph('Lưu ý: Nếu bạn chưa có file weights (chưa train xong), script main.py sẽ tự động tải mô hình yolov8n.pt cơ bản (sẽ không nhận diện đúng các loại nước của bạn mà chỉ nhận diện chai lọ chung chung). Để tắt màn hình nhận diện, bấm phím "q".')

    doc.save('3_HuongDanChay.docx')
    print("Đã tạo file 3_HuongDanChay.docx")


if __name__ == "__main__":
    create_intro()
    create_improvements()
    create_how_to_run()
