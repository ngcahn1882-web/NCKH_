import os
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeClassifier

# 1. Đường dẫn thư mục và đọc dữ liệu
try:
  BASE_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
  BASE_DIR = os.getcwd()

file_name = "Du_lieu_SV_Gop_Thong_tin_Tot_nghiep.xlsx"
file_path = os.path.join(BASE_DIR, file_name)

if not os.path.exists(file_path):
  excel_candidates = [
      f
      for f in os.listdir(BASE_DIR)
      if f.endswith((".xlsx", ".xls")) and not f.startswith("~$")
  ]
  matched = [f for f in excel_candidates if "Du_lieu_SV" in f]
  file_path = (
      os.path.join(BASE_DIR, matched[0])
      if matched
      else os.path.join(BASE_DIR, excel_candidates[0])
  )

print(f"=> Đường dẫn file xử lý: {file_path}")
df = pd.read_excel(file_path, sheet_name="SV_Tong_hop_Kem_TN", header=3)

# 2. Xử lý nhãn và tính toán đặc trưng điểm N1, N2, N3 (Cách 2 & 4)
df["Tốt nghiệp sớm"] = df["Tốt nghiệp sớm"].astype(str).str.strip()


def map_target(val):
  if val in ["Đúng hạn", "Sớm"]:
    return 1
  elif val == "Muộn":
    return 0
  return np.nan


df["Target"] = df["Tốt nghiệp sớm"].apply(map_target)
df["Nhan_Thuc_Te"] = df["Target"].map({1: "Tốt nghiệp", 0: "Không tốt nghiệp"})

df["Diem_N1"] = df[["HK1_22.23_ĐTBHT", "HK2_22.23_ĐTBHT"]].mean(axis=1)
df["Diem_N2"] = df[["HK1_23.24_ĐTBHT", "HK2_23.24_ĐTBHT"]].mean(axis=1)
df["Diem_N3"] = df[["HK1_24.25_ĐTBHT", "HK2_24.25_ĐTBHT"]].mean(axis=1)

features_base = ["Diem_N1", "Diem_N2", "Diem_N3"]
df_clean = df.dropna(subset=["Target"] + features_base).copy()
df_clean["Target"] = df_clean["Target"].astype(int)

# Bổ sung các biến phái sinh nội sinh từ N1, N2, N3
df_clean["GPA_3N"] = df_clean[features_base].mean(axis=1)
df_clean["Xu_Huong_N2_N1"] = df_clean["Diem_N2"] - df_clean["Diem_N1"]
df_clean["Xu_Huong_N3_N2"] = df_clean["Diem_N3"] - df_clean["Diem_N2"]
df_clean["Min_Diem_3N"] = df_clean[features_base].min(axis=1)

# Danh sách đặc trưng mở rộng từ N1, N2, N3
features_engineered = [
    "Diem_N1",
    "Diem_N2",
    "Diem_N3",
    "GPA_3N",
    "Xu_Huong_N2_N1",
    "Xu_Huong_N3_N2",
    "Min_Diem_3N",
]

X = df_clean[features_engineered]
y = df_clean["Target"]

# 3. Phân chia tập dữ liệu 70% Train - 30% Test (Bảo toàn tỷ lệ phân bố lớp)
X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X, y, df_clean.index, test_size=0.3, random_state=42, stratify=y
)

# 4. Tự động tìm bộ tham số tối ưu bằng GridSearchCV (Cách 1 & Cách 3)
param_grid = {
    "max_depth": [2, 3, 4, 5],
    "min_samples_split": [2, 5, 10, 15],
    "min_samples_leaf": [1, 2, 4, 6],
    "criterion": ["gini", "entropy"],
    "class_weight": [None, "balanced"],
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
grid_search = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    param_grid,
    cv=cv,
    scoring="accuracy",
    n_jobs=-1,
)
grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_
print(f"=> Cấu hình tối ưu nhất tìm được qua GridSearch: {grid_search.best_params_}")

# 5. Đánh giá kết quả
y_train_pred = best_model.predict(X_train)
y_test_pred = best_model.predict(X_test)
y_test_prob = np.max(best_model.predict_proba(X_test), axis=1)

acc_train = accuracy_score(y_train, y_train_pred)
acc_test = accuracy_score(y_test, y_test_pred)

print(f"\n=> Tỉ lệ đúng trên tập Huấn luyện (Train 70%): {acc_train * 100:.2f}%")
print(f"=> Tỉ lệ đúng trên tập Kiểm định (Test 30%):   {acc_test * 100:.2f}%\n")
print(
    classification_report(
        y_test,
        y_test_pred,
        target_names=["Không tốt nghiệp", "Tốt nghiệp"],
        digits=4,
    )
)

# 6. Xây dựng Dataframe kết quả xuất Excel
df_test_res = df_clean.loc[idx_test, ["Mã SV", "Lớp TN"]].copy()
for col in features_base:
  df_test_res[col] = X_test[col].round(2)
df_test_res["GPA_3N"] = X_test["GPA_3N"].round(2)
df_test_res["Nhan_Thuc_Te"] = df_clean.loc[idx_test, "Nhan_Thuc_Te"]
df_test_res["Nhan_Du_Doan"] = pd.Series(y_test_pred, index=idx_test).map(
    {1: "Tốt nghiệp", 0: "Không tốt nghiệp"}
)
df_test_res["Chinh_Xac_%"] = np.where(
    df_test_res["Nhan_Thuc_Te"] == df_test_res["Nhan_Du_Doan"], "100%", "0%"
)
df_test_res["Do_Tin_Cay_%"] = (y_test_prob * 100).round(2).astype(str) + "%"

df_summary = pd.DataFrame({
    "Chỉ số đánh giá": [
        "Tổng số mẫu",
        "Số sinh viên đoán trúng",
        "Số sinh viên đoán sai",
        "TỈ LỆ CHÍNH XÁC TỔNG THỂ (%)",
        "F1-Score bình quân (Weighted)",
    ],
    "Tập Test (30%)": [
        len(y_test),
        int(np.sum(y_test.values == y_test_pred)),
        int(np.sum(y_test.values != y_test_pred)),
        f"{acc_test * 100:.2f}%",
        f"{classification_report(y_test, y_test_pred, output_dict=True)['weighted avg']['f1-score']:.4f}",
    ],
    "Tập Train (70%)": [
        len(y_train),
        int(np.sum(y_train.values == y_train_pred)),
        int(np.sum(y_train.values != y_train_pred)),
        f"{acc_train * 100:.2f}%",
        f"{classification_report(y_train, y_train_pred, output_dict=True)['weighted avg']['f1-score']:.4f}",
    ],
})

output_file = os.path.join(
    BASE_DIR, "Ket_Qua_DecisionTree_Toi_Uu_GridSearch.xlsx"
)
with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
  df_test_res.to_excel(writer, sheet_name="Tap_Test_Du_Doan", index=False)
  df_summary.to_excel(writer, sheet_name="Tong_Hop_Chi_So_%", index=False)

print(f"=> ĐÃ XUẤT THÀNH CÔNG FILE: {output_file}")