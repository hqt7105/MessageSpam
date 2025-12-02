import numpy as np
from .classifier import classify_with_knn 

# 6. Pipeline classification cho user input
# CHỮ KÝ HÀM ĐÃ ĐÚNG: Nhận y_labels
def spam_classifier_pipeline(user_input, model, tokenizer, device, index, train_metadata, y_labels, k=3):
    """
    Thực hiện toàn bộ pipeline phân loại từ input của người dùng:
    1. Embed input.
    2. Tìm kiếm k-NN trong FAISS index.
    3. Trả về dự đoán cuối cùng (majority vote) và thông tin hàng xóm.
    """
    print(f"\n***Classifying: {user_input}***")
    
    # ***** LỆNH GỌI ĐÃ SỬA CHỮA: Truyền đủ 8 tham số, bao gồm y_labels *****
    prediction, neighbors = classify_with_knn(
        user_input, model, tokenizer, device, index, train_metadata, y_labels, k=k 
    )
    
    print(f"***Prediction: {prediction.upper()}***")
    print("\n***Top neighbors:")
    for i, neighbor in enumerate(neighbors, 1):
        print(f"{i}. Label: {neighbor['label']} | Score: {neighbor['score']:.4f}")
        print(f"   Message: {neighbor['message']}")

    labels = [n["label"] for n in neighbors]
    label_counts = {label: labels.count(label) for label in set(labels)}

    return {
        "prediction": prediction,
        "neighbors": neighbors,
        "label_distribution": label_counts
    }   