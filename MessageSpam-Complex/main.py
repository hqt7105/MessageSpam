import sys
import os
import numpy as np
# import traceback
from PyQt6 import QtWidgets, QtCore 
from main_ui import Ui_MainWindow 

# Import các module ML của bạn (Giả định chúng nằm trong src)
from src.data_loader import load_data
from src.embedding_model import load_model, get_embeddings
from src.faiss_index import build_faiss_index
from src.classifier import evaluate_knn_accuracy
from src.pipeline import spam_classifier_pipeline

# KHAI BÁO CÁC ĐƯỜNG DẪN CẦN THIẾT
DATASET_PATH = "2cls_spam_text_cls.csv"
EMBEDDINGS_CACHE = "embeddings_cache.npy"


# ----------------------------------------------------------------------
# BƯỚC 1: HÀM TẢI TÀI NGUYÊN
# ----------------------------------------------------------------------
def load_all_ml_resources(status_callback=None):
    """
    Hàm thực hiện toàn bộ quy trình tải và xây dựng Index (1/5 -> 4/5).
    """
    def update(message):
        if status_callback:
            status_callback(message)

    try:
        update("1/5: Tải mô hình dữ liệu mẫu...")
        messages, labels, y, metadata = load_data(DATASET_PATH) 
        N_samples = len(messages)
        update(f"   (Dữ liệu: {N_samples} mẫu đã được tải và làm sạch)")

        update("2/5: Tải mô hình ngôn ngữ...")
        model, tokenizer, device = load_model()

        cache_valid = False
        X_embeddings = None
        
        # logic tải/tạo embeddings
        if os.path.exists(EMBEDDINGS_CACHE):
            try:
                update("3/5: Tải embedding từ bộ nhớ đệm...")
                cached_embeddings = np.load(EMBEDDINGS_CACHE)
                if cached_embeddings.shape[0] == N_samples:
                    X_embeddings = cached_embeddings
                    cache_valid = True
                    update("   (Cache hợp lệ và khớp với dữ liệu hiện tại)")
                else:
                    update(f"   (Cache không hợp lệ. Đang tạo lại.)")
                    os.remove(EMBEDDINGS_CACHE) 
            except Exception:
                update(f"   (Lỗi đọc cache. Đang tạo lại.)")
                if os.path.exists(EMBEDDINGS_CACHE):
                    os.remove(EMBEDDINGS_CACHE) 
        
        if not cache_valid:
            update("3/5: Tạo embeddings...")
            X_embeddings = get_embeddings(messages, model, tokenizer, device)
            
            if X_embeddings.shape[0] != N_samples:
                raise ValueError(f"Lỗi tạo Embeddings: Đầu ra không khớp với đầu vào.")
                
            cache_dir = os.path.dirname(EMBEDDINGS_CACHE)
            if cache_dir: 
                os.makedirs(cache_dir, exist_ok=True)
            
            np.save(EMBEDDINGS_CACHE, X_embeddings)
        
        
        update("4/5: Xây dựng FAISS index...")
        X_train_emb, X_test_emb, train_metadata, test_metadata, index = build_faiss_index(
            X_embeddings, metadata
        )
        
        return model, tokenizer, device, index, train_metadata, y 

    except Exception as e:
        error_msg = f"LỖI KHỞI TẠO: {type(e).__name__} ({e})"
        update(f"\n❌ {error_msg}")
        raise Exception(error_msg)


# ----------------------------------------------------------------------
# BƯỚC 2: LỚP GUI 
# ----------------------------------------------------------------------
class SpamClassifierGUI(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        
        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)
        
        self.model = self.tokenizer = self.device = self.index = self.train_metadata = None
        self.y_labels = None 
        self.accuracy_value = None 
        
        try:
            self.result_output = self.ui.textBrowser
            self.classify_button = self.ui.pushButton
            self.input_text = self.ui.plainTextEdit
            self.status_label = self.ui.label
            self.reset_button = self.ui.pushButton_2 
            
            self.result_output.setReadOnly(True)
            self.status_label.setText("Phân loại tin nhắn spam")
            self.classify_button.setEnabled(False) 
            self.input_text.setEnabled(False)
            self.reset_button.setEnabled(False) 
            self.update_output("Chuẩn bị tải mô hình...", color="blue") 

            self.classify_button.clicked.connect(self.classify_message)
            self.reset_button.clicked.connect(self.reset_gui) 
            
        except AttributeError as e:
            error_msg = f"LỖI KHỞI TẠO: Tên widget không khớp ({e})."
            self.ui.label.setText(error_msg)
            
        QtCore.QTimer.singleShot(100, self.load_resources_in_gui)


    def update_output(self, message, color="black"):
        if self.result_output is None: return
        html_message = f'<p style="color:{color}; margin: 0; padding: 0;">{message}</p>'
        self.result_output.append(html_message)
        QtWidgets.QApplication.processEvents()
        
    def display_accuracy(self):
        """Hàm trợ giúp để hiển thị Accuracy đã lưu."""
        if self.accuracy_value is not None:
            # Sửa đổi: Chỉ hiển thị kết quả, không thêm dòng phân cách vào đây
            self.update_output(f"✅ Độ chính xác K-NN trên tập Test: **{self.accuracy_value * 100:.2f}%**", "darkgreen")
        # Nếu accuracy_value là None, không làm gì cả


    def reset_gui(self):
        """Xóa toàn bộ dữ liệu trên Form và đưa về trạng thái sẵn sàng."""
        if self.input_text:
            self.input_text.clear()
        
        self.result_output.clear() 
        
        # HIỂN THỊ LẠI ACCURACY SAU KHI RESET (kèm dòng phân cách)
        self.display_accuracy()
        self.update_output("===========================================", "gray") 
        
        self.status_label.setText("Phân loại tin nhắn spam")
        
        if self.classify_button:
            self.classify_button.setEnabled(True)
        if self.input_text:
            self.input_text.setEnabled(True)
        if self.reset_button:
            self.reset_button.setEnabled(True)
            
        self.update_output("Hệ thống đã được reset. Sẵn sàng nhập tin nhắn mới.", "blue")
        self.update_output("===========================================", "gray")


    def load_resources_in_gui(self):
        if not self.result_output: return
        
        self.status_label.setText("Đang tải tài nguyên ML...")
        self.update_output("===========================================", "gray")

        try:
            # Tải tài nguyên và in ra các bước chi tiết (1/5 -> 4/5)
            self.model, self.tokenizer, self.device, self.index, self.train_metadata, self.y_labels = \
                load_all_ml_resources(status_callback=self.update_output)
            
            # BƯỚC 5/5: TÍNH ĐỘ CHÍNH XÁC
            self.update_output("\n5/5: Đánh giá độ chính xác mô hình K-NN...")
            
            accuracy = None
            
            try:
                accuracy_result = evaluate_knn_accuracy(
                    self.index, 
                    self.train_metadata, 
                    self.y_labels 
                )
                
                if isinstance(accuracy_result, dict):
                    accuracy = accuracy_result.get('accuracy')

                if isinstance(accuracy, (float, int)):
                    self.accuracy_value = accuracy 
                    
                    # <<< KHÔI PHỤC HIỂN THỊ ĐỘ CHÍNH XÁC VÀ DÒNG PHÂN CÁCH >>>
                    self.update_output("-------------------------------------------", "gray")
                    self.display_accuracy() 
                    self.update_output("===========================================", "gray") 
                    
                else:
                    self.update_output(f"   ⚠️ Không thể trích xuất giá trị Accuracy.", "orange")

            except Exception: 
                self.update_output(f"   ❌ Lỗi khi tính Accuracy.", "red")

            # --- KẾT THÚC QUY TRÌNH TẢI ---
            self.update_output("\n✅ HỆ THỐNG SẴN SÀNG! (Đã tải xong)", "darkgreen")
            
            if self.classify_button: self.classify_button.setEnabled(True) 
            if self.input_text: self.input_text.setEnabled(True) 
            if self.reset_button: self.reset_button.setEnabled(True) 
            self.status_label.setText("Hệ thống SẴN SÀNG!")

        except Exception:
            # Xử lý lỗi
            self.result_output.clear()
            self.update_output(f"\n❌ LỖI KHỞI TẠO! Không thể tiếp tục.", "red")
            if self.classify_button: self.classify_button.setEnabled(False)
            if self.input_text: self.input_text.setEnabled(False)
            if self.reset_button: self.reset_button.setEnabled(True) 


    def classify_message(self):
        if not self.index or not self.input_text or not self.classify_button or self.y_labels is None:
            self.update_output("Hệ thống chưa sẵn sàng, UI bị lỗi, hoặc Labels (y) bị thiếu.", "orange")
            return

        raw_text = self.input_text.toPlainText()
        messages = [line.strip() for line in raw_text.split('\n') if line.strip()]

        if not messages: 
            return self.update_output("⚠️ Vui lòng nhập ít nhất một tin nhắn.", "orange")

        self.classify_button.setEnabled(False) 
        if self.reset_button: self.reset_button.setEnabled(False) 
        
        self.update_output("\n\n###########################################", "blue")
        self.update_output(f"Đang phân loại {len(messages)} tin nhắn mới...", "blue")
        self.update_output("###########################################", "blue")

        try:
            for i, message in enumerate(messages):
                
                self.update_output(f"\n--- TIN NHẮN {i+1}/{len(messages)} ---", "black")
                self.update_output(f"Nội dung: {message[:100]}...", "gray")
                
                raw_result = spam_classifier_pipeline(
                    message, self.model, self.tokenizer, self.device, 
                    self.index, self.train_metadata, self.y_labels
                )
                
                prediction_final = "UNKNOWN"
                neighbor_details = []
                confidence_score = 0.0 
                
                if isinstance(raw_result, dict):
                    prediction_label = raw_result.get('prediction', 'UNKNOWN')
                    prediction_final = str(prediction_label).upper()
                    neighbor_details = raw_result.get('neighbors', [])
                    
                    # LOGIC TÍNH TỶ LỆ ĐỒNG THUẬN K-NN
                    if neighbor_details:
                        predictions = [str(n.get('label', 'N/A')).upper() for n in neighbor_details]
                        k = len(predictions)
                        
                        count_agreed = sum(1 for label in predictions if label == prediction_final)
                        confidence_score = count_agreed / k if k > 0 else 0.0

                else:
                    prediction_final = str(raw_result).upper() 

                
                # HIỂN THỊ KẾT QUẢ
                self.update_output(f"✅ KẾT QUẢ: {prediction_final} | Điểm tin cậy: {confidence_score * 100:.2f}%", "darkgreen")
                
                # HIỂN THỊ CHI TIẾT HÀNG XÓM
                if neighbor_details:
                    self.update_output(f"Chi tiết hàng xóm (Top {len(neighbor_details)}):", "black")
                    for j, neighbor in enumerate(neighbor_details):
                        
                        label = neighbor.get('Label', neighbor.get('label', 'N/A'))
                        score = neighbor.get('Score', neighbor.get('score', 'N/A'))
                        neighbor_message = neighbor.get('Message', neighbor.get('Text', neighbor.get('message', 'Nội dung không có sẵn')))
                        
                        if isinstance(score, (int, float)):
                            detail_line = f"   {j+1}. Label: {label} | Score: {score:.4f}"
                        else:
                            detail_line = f"   {j+1}. Label: {label} | Score: {score}"
                        
                        self.update_output(detail_line, "brown")
                        self.update_output(f"     Message: {neighbor_message[:70]}...", "purple")
                else:
                    self.update_output("      *LƯU Ý: Không tìm thấy chi tiết hàng xóm trong dữ liệu trả về của pipeline.", "red")


            final_status = f"✅ HOÀN TẤT: {len(messages)} tin nhắn đã được phân loại."
            self.update_output("\n" + final_status, "darkgreen")
            self.status_label.setText(final_status)
            
        except Exception as e:
            self.update_output(f"❌ LỖI PHÂN LOẠI (Hàng loạt): {e}", "red")
        finally:
            if self.classify_button: self.classify_button.setEnabled(True)
            if self.reset_button: self.reset_button.setEnabled(True) 


# ----------------------------------------------------------------------
# BƯỚC 3: ĐIỂM KHỞI ĐỘNG CHÍNH (Chạy GUI)
# ----------------------------------------------------------------------
if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    window = SpamClassifierGUI()
    if window:
        window.show()
        sys.exit(app.exec())
    else:
        sys.exit(1)