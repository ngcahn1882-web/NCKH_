import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

# 1. Đọc dữ liệu
file_path = "Du_lieu_SV_Gop_Thong_tin_Tot_nghiep_1.xlsx"
df = pd.read_excel(file_path, sheet_name="SV_Tong_hop_Kem_TN", header=3)

# 2. Xử lý nhãn Target: Đúng hạn + Sớm = 1 (Tốt nghiệp), Muộn = 0 (Không tốt nghiệp)
clean_tn = df["Tốt nghiệp sớm"].astype(str).str.strip()
df["Target"] = clean_tn.apply(
    lambda x: 1 if x in ["Đúng hạn", "Sớm"] else (0 if x == "Muộn" else np.nan)
)
df_clean = df.dropna(subset=["Target"]).copy()
df_clean["Target"] = df_clean["Target"].astype(int)

# 3. Lựa chọn danh sách đặc trưng (ĐTBHT và ĐRL qua các học kỳ)
feature_cols = [
    col
    for col in df_clean.columns
    if any(k in col for k in ["ĐTBHT", "Tổng điểm_Khoa"])
]

X = df_clean[feature_cols].copy()
y = df_clean["Target"].values

# 4. Xử lý giá trị khuyết và Chuẩn hóa dữ liệu
imputer = SimpleImputer(strategy="median")
X_imputed = imputer.fit_transform(X)

# 5. Phân chia 70% Train - 30% Test có Stratified
X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X_imputed,
    y,
    df_clean.index,
    test_size=0.3,
    random_state=42,
    stratify=y,
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 6. Xây dựng và Huấn luyện mô hình Mạng Nơ-ron Nhân tạo (ANN)
ann = MLPClassifier(
    hidden_layer_sizes=(64, 32),
    activation="relu",
    solver="adam",
    alpha=0.001,
    batch_size=32,
    learning_rate_init=0.01,
    max_iter=500,
    random_state=42,
)
ann.fit(X_train_scaled, y_train)

# 7. Dự đoán trên tập Test
y_pred = ann.predict(X_test_scaled)
y_prob = ann.predict_proba(X_test_scaled)[:, 1]

# 8. Tạo DataFrame kết quả chi tiết tập Test
test_results = df_clean.loc[idx_test, ["Mã SV", "HK1_22.23_LỚP"]].copy()
test_results["Nhan_Thuc_Te"] = [
    "Tốt nghiệp" if val == 1 else "Không tốt nghiệp" for val in y_test
]
test_results["Nhan_Du_Doan_ANN"] = [
    "Tốt nghiệp" if val == 1 else "Không tốt nghiệp" for val in y_pred
]
test_results["Xac_Suat_Tot_Nghiep"] = np.round(y_prob * 100, 2)
test_results["Ket_Qua_Danh_Gia"] = np.where(
    y_test == y_pred, "Chính xác", "Sai lệch"
)

# 9. Báo cáo hiệu năng
report_dict = classification_report(
    y_test,
    y_pred,
    target_names=["Không tốt nghiệp (Muộn)", "Tốt nghiệp (Đúng hạn + Sớm)"],
    output_dict=True,
)
df_report = pd.DataFrame(report_dict).transpose().reset_index()

# 10. Xuất ra file Excel
output_filename = "Ket_qua_Du_doan_ANN_Tot_Nghiep.xlsx"
with pd.ExcelWriter(output_filename, engine="openpyxl") as writer:
  test_results.to_excel(writer, sheet_name="Chi_Tiet_Du_Doan", index=False)
  df_report.to_excel(writer, sheet_name="Bao_Cao_Hieu_Nang", index=False)

print(f"Đã xuất thành công file: {output_filename}")