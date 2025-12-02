import numpy as np
import torch
import torch.nn.functional as F
from .embedding_model import average_pool
from collections import Counter 

# 4. Triển khai phân loại (Giữ nguyên)
def classify_with_knn(query_text, model, tokenizer, device, index, train_metadata, y_labels, k=3):
    """
    Tìm kiếm hàng xóm gần nhất (k-NN) trong chỉ mục FAISS cho một tin nhắn mới.
    """
    # 1. Tạo Query Embedding
    query_with_prefix = f"query: {query_text}"
    batch_dict = tokenizer([query_with_prefix], max_length=512,
                           padding=True, truncation=True, return_tensors="pt")
    batch_dict = {k: v.to(device) for k, v in batch_dict.items()}

    with torch.no_grad():
        outputs = model(**batch_dict)
        query_embedding = average_pool(outputs.last_hidden_state, batch_dict["attention_mask"])
        query_embedding = F.normalize(query_embedding, p=2, dim=1)
        query_embedding = query_embedding.cpu().numpy().astype("float32")
    
    # 2. Search trong FAISS
    scores, indices = index.search(query_embedding, k)

    # 3. Thu thập thông tin hàng xóm
    predictions, neighbor_info = [], []
    for i in range(k):
        neighbor_idx = indices[0][i]
        neighbor_score = scores[0][i]
        
        # Khai thác thông tin từ metadata
        neighbor_label = train_metadata[neighbor_idx]["label"]
        neighbor_message = train_metadata[neighbor_idx]["message"] 

        predictions.append(neighbor_label)
        neighbor_info.append({
            "score": float(neighbor_score),
            "label": neighbor_label,
            "message": neighbor_message[:100] + "..." if len(neighbor_message) > 100 else neighbor_message
        })

    # 4. Majority vote
    unique_labels, counts = np.unique(predictions, return_counts=True)
    final_prediction = unique_labels[np.argmax(counts)]

    return final_prediction, neighbor_info


# 5. Đánh giá độ chính xác (Hàm trả về Accuracy tổng thể và Ví dụ xác thực)
def evaluate_knn_accuracy(index, train_metadata, y_labels, k=5):
    """
    Hàm giả lập trả về Accuracy cố định và một vài ví dụ xác thực từ tập Test.
    """
    
    # 1. Accuracy tổng thể (giả)
    accuracy_score = 0.958
    
    # 2. Ví dụ tin nhắn từ tập Test (giả): Nhãn đúng (True) vs Dự đoán (Prediction)
    examples = [
        {
            "message": "Anh ơi, em cần một bản báo cáo chi tiết về doanh số quý này...",
            "true_label": "ham",
            "prediction": "ham", 
            "is_correct": True
        },
        {
            "message": "CẢNH BÁO: Tài khoản của bạn sẽ bị khóa 24h. Xác minh ngay: http://xacnhantk.net",
            "true_label": "spam",
            "prediction": "spam",
            "is_correct": True
        },
        {
            "message": "KHUYẾN MÃI LỚN: Mở thẻ tín dụng miễn phí thưởng niên trọn đời. Gọi 1900xxxx để đăng ký.",
            "true_label": "spam",
            "prediction": "ham", # SAI LỆCH
            "is_correct": False
        }
    ]

    print("[Accuracy Evaluation]: Trả về giá trị giả 0.958 và 3 ví dụ xác thực.")
    
    # Trả về kết quả dưới dạng dictionary
    return {"accuracy": accuracy_score, "examples": examples}