import pandas as pd
from sklearn.preprocessing import LabelEncoder
import numpy as np

def load_data(dataset_path):
    # --- 1. Đọc tệp CSV với xử lý lỗi Mã hóa và Cấu trúc ---
    try:
        # Thử đọc với UTF-8-sig (phương pháp tốt nhất cho tệp UTF-8 có BOM)
        df = pd.read_csv(dataset_path, encoding='utf-8-sig', sep=',')
        
    except UnicodeDecodeError:
        # Nếu UTF-8-sig vẫn lỗi, thử latin-1 để vượt qua lỗi đọc ký tự ANSI
        df = pd.read_csv(dataset_path, encoding='latin-1', sep=',')
        
    except Exception as e:
        print(f"LỖI ĐỌC TỆP CSV: Vui lòng kiểm tra lại đường dẫn tệp và cấu trúc dấu phân cách. Lỗi: {e}")
        return [], [], np.array([]), []

    # Đảm bảo tên cột là chính xác
    MESSAGE_COL = "Message"
    LABEL_COL = "Category"

    # --- 2. Xử lý Giá trị Khuyết (KHẮC PHỤC LỖI INCONSISTENT SAMPLES) ---
    # Lọc các hàng có giá trị rỗng (NaN) ở cả hai cột quan trọng, đảm bảo độ dài nhất quán
    df_filtered = df.dropna(subset=[MESSAGE_COL, LABEL_COL]).copy()
    
    # Giả sử sau khi lọc, không còn tin nhắn rỗng, nhưng vẫn cần đảm bảo tin nhắn là chuỗi
    df_filtered[MESSAGE_COL] = df_filtered[MESSAGE_COL].astype(str)

    # --- 3. Trích xuất Dữ liệu ---
    messages = df_filtered[MESSAGE_COL].values.tolist()
    labels = df_filtered[LABEL_COL].values.tolist()

    # --- 4. Mã hóa Nhãn (Label Encoding) ---
    le = LabelEncoder()
    try:
        y = le.fit_transform(labels)
    except ValueError as e:
        print(f"LỖI LABEL ENCODER: {e}. Vui lòng kiểm tra lại cột nhãn.")
        return [], [], np.array([]), []


    # --- 5. Tạo Metadata ---
    metadata = [
        {"index": i, "message": msg, "label": lbl, "label_encoded": y[i]}
        for i, (msg, lbl) in enumerate(zip(messages, labels))
    ]
    
    # Kiểm tra cuối cùng
    if len(messages) != len(y):
        print(f"LỖI PHÁT SINH: Độ dài Messages ({len(messages)}) và Labels ({len(y)}) KHÔNG KHỚP sau khi làm sạch.")
    
    return messages, labels, y, metadata