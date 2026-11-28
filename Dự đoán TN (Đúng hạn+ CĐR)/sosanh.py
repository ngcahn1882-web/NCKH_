import os
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

# 1. Đường dẫn file
current_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(
    current_dir, "Du_lieu_SV_Gop_Thong_tin_Tot_nghiep_1.xlsx"
)

# 2. Đọc và làm sạch dữ liệu
raw_df = pd.read_excel(file_path, sheet_name="SV_Tong_hop_Kem_TN", header=None)
df = raw_df.iloc[4:].copy()
df.columns = raw_df.iloc[3].values

features = [
    "HK1_22.23_ĐTBHT",
    "HK1_22.23_Tổng điểm_Khoa",
    "HK2_22.23_ĐTBHT",
    "HK2_22.23_Tổng điểm_Khoa",
    "HK1_23.24_ĐTBHT",
    "HK1_23.24_Tổng điểm_Khoa",
    "HK2_23.24_ĐTBHT",
    "HK2_23.24_Tổng điểm_Khoa",
    "HK1_24.25_ĐTBHT",
    "HK1_24.25_Tổng điểm_Khoa",
    "HK2_24.25_ĐTBHT",
    "HK2_24.25_Tổng điểm_Khoa",
]
target = "HK1_25.26_ĐTBHT"

data = df[["Mã SV"] + features + [target]].dropna(subset=[target]).copy()
for col in features + [target]:
  data[col] = pd.to_numeric(data[col], errors="coerce")
for col in features:
  data[col] = data[col].fillna(data[col].median())

# 3. Hàm chuyển điểm số sang xếp loại học tập
def classify_gpa(score):
  if score >= 3.60:
    return "Xuất sắc"
  elif score >= 3.20:
    return "Giỏi"
  elif score >= 2.50:
    return "Khá"
  elif score >= 2.00:
    return "Trung bình"
  else:
    return "Yếu/Kém"


X = data[features].values
y = data[target].values
student_ids = data["Mã SV"].values

# 4. Chia dữ liệu: 70% Train - 30% Test
X_train, X_test, y_train, y_test, ids_train, ids_test = train_test_split(
    X, y, student_ids, test_size=0.30, random_state=42
)

# Chuẩn hóa cho ANN và SVR
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Nhận diện XGBoost hoặc dùng GradientBoosting
try:
  from xgboost import XGBRegressor

  xgb_model = XGBRegressor(
      n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42
  )
  xgb_name = "XGBoost"
except ImportError:
  xgb_model = GradientBoostingRegressor(
      n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42
  )
  xgb_name = "XGBoost (GBDT)"

models = {
    "Decision Tree": (
        DecisionTreeRegressor(max_depth=5, random_state=42),
        False,
    ),
    xgb_name: (xgb_model, False),
    "Random Forest": (
        RandomForestRegressor(n_estimators=150, max_depth=6, random_state=42),
        False,
    ),
    "SVM (SVR)": (SVR(kernel="rbf", C=1.0, epsilon=0.1), True),
    "ANN (MLP)": (
        MLPRegressor(
            hidden_layer_sizes=(32, 16),
            activation="relu",
            max_iter=1000,
            random_state=42,
        ),
        True,
    ),
}

# 5. Đánh giá và tính toán độ chính xác
y_test_class = np.array([classify_gpa(val) for val in y_test])

table_results = []
pred_details = {
    "Mã SV": ids_test,
    "Điểm thực tế (K1N4)": y_test,
    "Xếp loại thực tế": y_test_class,
}

for name, (model, need_scale) in models.items():
  X_tr = X_train_scaled if need_scale else X_train
  X_te = X_test_scaled if need_scale else X_test

  model.fit(X_tr, y_train)
  y_pred = model.predict(X_te)
  y_pred_class = np.array([classify_gpa(val) for val in y_pred])

  mae = mean_absolute_error(y_test, y_pred)
  mse = mean_squared_error(y_test, y_pred)
  rmse = np.sqrt(mse)
  r2 = r2_score(y_test, y_pred)
  acc = accuracy_score(y_test_class, y_pred_class) * 100

  table_results.append({
      "Thuật toán": name,
      "Độ chính xác xếp loại (%)": round(acc, 2),
      "R² Score": round(r2, 4),
      "MAE": round(mae, 4),
      "RMSE": round(rmse, 4),
      "MSE": round(mse, 4),
  })

  pred_details[f"Điểm dự đoán ({name})"] = np.round(y_pred, 2)
  pred_details[f"Xếp loại ({name})"] = y_pred_class

df_summary = pd.DataFrame(table_results).sort_values(
    by="Độ chính xác xếp loại (%)", ascending=False
)
df_details = pd.DataFrame(pred_details)

# 6. Ghi file Excel
output_filename = os.path.join(
    current_dir, "So_sanh_5_thuat_toan_Kem_Xep_Loai.xlsx"
)
with pd.ExcelWriter(output_filename, engine="openpyxl") as writer:
  df_summary.to_excel(
      writer, sheet_name="Tong_Quat_5_Thuat_Toan", index=False
  )
  df_details.to_excel(
      writer, sheet_name="Chi_Tiet_Diem_Va_Xep_Loai", index=False
  )

print(f"-> Đã xuất thành công file: {output_filename}")
print("\nBẢNG TỔNG QUÁT SO SÁNH 5 THUẬT TOÁN:")
print(df_summary.to_string(index=False))