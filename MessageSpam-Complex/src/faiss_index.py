import faiss
from sklearn.model_selection import train_test_split

# 3.3. Tạo FAISS index và chia dữ liệu
# Đã loại bỏ tham số y vì nó không được sử dụng và gây ra lỗi phân tầng
def build_faiss_index(X_embeddings, metadata, test_size=0.1, seed=42):
    train_indices, test_indices = train_test_split(
        range(len(X_embeddings)), test_size=test_size, random_state=seed
    )

    # Tách embeddings và metadata
    X_train_emb = X_embeddings[train_indices]
    X_test_emb = X_embeddings[test_indices]

    train_metadata = [metadata[i] for i in train_indices]
    test_metadata = [metadata[i] for i in test_indices]

    # Tạo FAISS index
    embedding_dim = X_train_emb.shape[1]
    # IndexFlatIP sử dụng Inner Product (Cosine Similarity)
    index = faiss.IndexFlatIP(embedding_dim) 
    index.add(X_train_emb.astype("float32"))

    # Lưu ý: Chúng ta không trả về y vì nó không được sử dụng
    return X_train_emb, X_test_emb, train_metadata, test_metadata, index