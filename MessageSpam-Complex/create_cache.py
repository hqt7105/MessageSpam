import numpy as np
from src.data_loader import load_data
from src.embedding_model import load_model, get_embeddings
import os
import pandas as pd

DATASET_PATH = "2cls_spam_text_cls.csv"
EMBEDDINGS_CACHE = r"C:\MessageSpam-Complex\embeddings_cache.npy"
# Dùng encoding='utf-8'
df = pd.read_csv(DATASET_PATH, encoding='utf-8-sig')

# Kiểm tra xem tiếng Việt đã đúng chưa
print(df.head())

print("Loading dataset...")
messages, labels, y, metadata = load_data(DATASET_PATH)

print("Loading model...")
model, tokenizer, device = load_model()

print("Creating embeddings...")
X_embeddings = get_embeddings(messages, model, tokenizer, device)
X_embeddings = np.array(X_embeddings)  # Đảm bảo là numpy array

np.save(EMBEDDINGS_CACHE, X_embeddings)
print(f"Da luu embeddings vao {EMBEDDINGS_CACHE}")
print("Kích thước embeddings:", X_embeddings.shape)
print("File tồn tại:", os.path.exists(EMBEDDINGS_CACHE))