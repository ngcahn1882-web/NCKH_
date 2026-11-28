import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
import openpyxl

# Kiểm tra thư viện xgboost, nếu chưa có sẽ tự động dùng GradientBoostingClassifier của sklearn
try:
    from xgboost import XGBClassifier
    USE_XGB = True
except ImportError:
    from sklearn.ensemble import GradientBoostingClassifier
    USE_XGB = False

# 1. Đọc dữ liệu từ file gốc
file_in = 'Du_lieu_SV_Gop_Thong_tin_Tot_nghiep_1.xlsx'
df_raw = pd.read_excel(file_in, sheet_name='SV_Tong_hop_Kem_TN')

# Lấy dòng tiêu đề chuẩn
df = df_raw.iloc[3:].copy()
df.columns = df_raw.iloc[2].values

# 2. Tiền xử lý nhãn mục tiêu
# Đúng hạn + Sớm -> Tốt nghiệp ; Muộn -> Không tốt nghiệp
def map_label(val):
    val_str = str(val).strip()
    if val_str in ['Đúng hạn', 'Sớm']:
        return 'Tốt nghiệp'
    else:
        return 'Không tốt nghiệp'

df['Thực tế'] = df['Tốt nghiệp sớm'].apply(map_label)
# Mã hóa nhãn dạng số cho XGBoost (0: Không tốt nghiệp, 1: Tốt nghiệp)
df['Target_num'] = df['Thực tế'].apply(lambda x: 1 if x == 'Tốt nghiệp' else 0)

# 3. Tính điểm trung bình các năm học
dtb_cols = ['HK1_22.23_ĐTBHT', 'HK2_22.23_ĐTBHT', 
            'HK1_23.24_ĐTBHT', 'HK2_23.24_ĐTBHT', 
            'HK1_24.25_ĐTBHT', 'HK2_24.25_ĐTBHT']

for col in dtb_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')

df['Điểm Năm 1'] = df[['HK1_22.23_ĐTBHT', 'HK2_22.23_ĐTBHT']].mean(axis=1)
df['Điểm Năm 2'] = df[['HK1_23.24_ĐTBHT', 'HK2_23.24_ĐTBHT']].mean(axis=1)
df['Điểm Năm 3'] = df[['HK1_24.25_ĐTBHT', 'HK2_24.25_ĐTBHT']].mean(axis=1)

# 4. Mã hóa các cột điều kiện chuẩn đầu ra
cond_cols = ['GDTC', 'GDQP&AN', 'CĐR Ngoại ngữ', 'Chuẩn CNTT', 'CĐR CTĐT']
for col in cond_cols:
    df[col + '_num'] = df[col].apply(lambda x: 1 if str(x).strip().lower() in ['x', 'y', '1'] else 0)

df['Tổng số TCTL_num'] = pd.to_numeric(df['Tổng số TCTL'], errors='coerce').fillna(0)

# Tập đặc trưng
feature_cols = ['Điểm Năm 1', 'Điểm Năm 2', 'Điểm Năm 3', 
                'GDTC_num', 'GDQP&AN_num', 'CĐR Ngoại ngữ_num', 'Chuẩn CNTT_num', 'CĐR CTĐT_num', 'Tổng số TCTL_num']

# Lọc bỏ dòng thiếu dữ liệu
df_clean = df.dropna(subset=['Điểm Năm 1', 'Điểm Năm 2', 'Điểm Năm 3', 'Thực tế']).copy()
df_clean['Mã SV'] = df_clean['Mã SV'].astype(str).str.strip()

X = df_clean[feature_cols]
y_num = df_clean['Target_num']
y_text = df_clean['Thực tế']

# 5. Phân chia ngẫu nhiên tập dữ liệu (70% Train - 30% Test)
X_train, X_test, y_train_num, y_test_num, indices_train, indices_test = train_test_split(
    X, y_num, df_clean.index, test_size=0.3, stratify=y_num
)

# 6. Huấn luyện mô hình XGBoost / Gradient Boosting
if USE_XGB:
    model = XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42, eval_metric='logloss')
    model.fit(X_train, y_train_num)
    y_pred_num_test = model.predict(X_test)
    proba_test = model.predict_proba(X_test)
    
    y_pred_num_all = model.predict(X)
    proba_all = model.predict_proba(X)
    
    # Map lại kết quả về chuỗi văn bản
    y_pred_test = np.where(y_pred_num_test == 1, 'Tốt nghiệp', 'Không tốt nghiệp')
    y_pred_all = np.where(y_pred_num_all == 1, 'Tốt nghiệp', 'Không tốt nghiệp')
    
    idx_khong_tn = 0
    idx_tn = 1
else:
    model = GradientBoostingClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42)
    model.fit(X_train, df_clean.loc[indices_train, 'Thực tế'])
    y_pred_test = model.predict(X_test)
    proba_test = model.predict_proba(X_test)
    
    y_pred_all = model.predict(X)
    proba_all = model.predict_proba(X)
    
    classes = list(model.classes_)
    idx_khong_tn = classes.index('Không tốt nghiệp')
    idx_tn = classes.index('Tốt nghiệp')

# 7. Đóng gói kết quả toàn bộ dữ liệu
df_clean['Vai trò'] = 'Train (Huấn luyện)'
df_clean.loc[indices_test, 'Vai trò'] = 'Test (Kiểm thử)'
df_clean['Dự đoán'] = y_pred_all
df_clean['XS Không tốt nghiệp (%)'] = np.round(proba_all[:, idx_khong_tn] * 100, 2)
df_clean['XS Tốt nghiệp (%)'] = np.round(proba_all[:, idx_tn] * 100, 2)
df_clean['Kết quả'] = np.where(df_clean['Thực tế'] == df_clean['Dự đoán'], 'Đúng', 'Lệch')

# Đóng gói dữ liệu xuất file
df_test = df_clean.loc[indices_test].copy().reset_index(drop=True)
df_test['STT'] = range(1, len(df_test) + 1)

df_all = df_clean.copy().reset_index(drop=True)
df_all['STT'] = range(1, len(df_all) + 1)

cols_export_test = ['STT', 'Mã SV', 'Điểm Năm 1', 'Điểm Năm 2', 'Điểm Năm 3', 
                    'Thực tế', 'Dự đoán', 'XS Không tốt nghiệp (%)', 'XS Tốt nghiệp (%)', 'Kết quả']

cols_export_all = ['STT', 'Mã SV', 'Vai trò', 'Điểm Năm 1', 'Điểm Năm 2', 'Điểm Năm 3', 
                   'Thực tế', 'Dự đoán', 'XS Không tốt nghiệp (%)', 'XS Tốt nghiệp (%)', 'Kết quả']

# 8. Ghi dữ liệu vào Excel đúng Format file ANN_2.xlsx
file_out = 'XGBoost_Output.xlsx'
wb = openpyxl.Workbook()
wb.remove(wb.active)  # Xóa sheet mặc định

# --- SHEET 1: Tong_Quan_Ket_Qua ---
ws1 = wb.create_sheet(title='Tong_Quan_Ket_Qua')
ws1.append([])
ws1.append(['', 'BÁO CÁO DỰ ĐOÁN TIẾN ĐỘ TỐT NGHIỆP (TỐT NGHIỆP / KHÔNG TỐT NGHIỆP)'])
ws1.append(['', 'Mô hình: XGBoost (Extreme Gradient Boosting) | Chia ngẫu nhiên: 70% Train - 30% Test'])
ws1.append([])

y_test_text = df_clean.loc[indices_test, 'Thực tế']
acc = accuracy_score(y_test_text, y_pred_test)
f1 = f1_score(y_test_text, y_pred_test, average='macro')

ws1.append(['', 'Tổng số SV', 'Tỷ lệ Train/Test', 'Số SV Train (70%)', 'Số SV Test (30%)', 'Accuracy Test (%)', 'Macro F1 (%)'])
ws1.append(['', len(df_clean), '70% - 30%', len(X_train), len(X_test), f"{acc*100:.2f}%", f"{f1*100:.2f}%"])
ws1.append([])
ws1.append([])

correct_test = (df_test['Kết quả'] == 'Đúng').sum()
wrong_test = (df_test['Kết quả'] == 'Lệch').sum()
ws1.append(['', 'Tập Đánh Giá', 'Số Lượng SV', 'Dự Đoán Đúng', 'Dự Đoán Lệch', 'Độ Chính Xác (%)'])
ws1.append(['', 'Tập Kiểm thử (Test 30%)', len(df_test), correct_test, wrong_test, f"{acc*100:.2f}%"])

# --- SHEET 2: Tap_Kiem_Thu_Test ---
ws2 = wb.create_sheet(title='Tap_Kiem_Thu_Test')
ws2.append([])
ws2.append([])
ws2.append([])
ws2.append([''] + cols_export_test)
for row in df_test[cols_export_test].values:
    ws2.append([''] + list(row))

# --- SHEET 3: Toan_Bo_Du_Lieu_Train_Test ---
ws3 = wb.create_sheet(title='Toan_Bo_Du_Lieu_Train_Test')
ws3.append([])
ws3.append([])
ws3.append([])
ws3.append([''] + cols_export_all)
for row in df_all[cols_export_all].values:
    ws3.append([''] + list(row))

# Lưu file kết quả
try:
    wb.save(file_out)
    print(f"=== HUẤN LUYỆN XGBOOST THÀNH CÔNG ===")
    print(f"Độ chính xác Tập Test (Accuracy): {acc*100:.2f}%")
    print(f"Chỉ số Macro F1: {f1*100:.2f}%")
    print(f"File kết quả đã được xuất tại: C:\\xampp\\htdocs\\NCKH3\\{file_out}")
except PermissionError:
    print(f"\n[LỖI]: Hãy ĐÓNG file Excel '{file_out}' nếu đang mở và chạy lại!")