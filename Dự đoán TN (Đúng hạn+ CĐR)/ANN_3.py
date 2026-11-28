import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. ĐỌC VÀ TIỀN XỬ LÝ DỮ LIỆU
file_input = 'Du_lieu_SV_Gop_Thong_tin_Tot_nghiep_1.xlsx'
df = pd.read_excel(file_input, sheet_name='SV_Tong_hop_Kem_TN', header=3)

# Tính điểm TB các năm để hiển thị trực quan giống ANN_3
df['Điểm Năm 1'] = (
    df[['HK1_22.23_ĐTBHT', 'HK2_22.23_ĐTBHT']].mean(axis=1).round(3)
)
df['Điểm Năm 2'] = (
    df[['HK1_23.24_ĐTBHT', 'HK2_23.24_ĐTBHT']].mean(axis=1).round(3)
)
df['Điểm Năm 3'] = (
    df[['HK1_24.25_ĐTBHT', 'HK2_24.25_ĐTBHT']].mean(axis=1).round(3)
)

# Gán nhãn mục tiêu: Đúng hạn + Sớm = Tốt nghiệp (1), Muộn = Không tốt nghiệp (0)
target_raw = df['Tốt nghiệp sớm'].astype(str).str.strip()
df['Thực tế'] = target_raw.apply(
    lambda x: 'Tốt nghiệp' if x in ['Đúng hạn', 'Sớm'] else 'Không tốt nghiệp'
)
df['Target'] = target_raw.apply(lambda x: 1 if x in ['Đúng hạn', 'Sớm'] else 0)

# Loại bỏ các cột thông tin xét tốt nghiệp để tránh rò rỉ dữ liệu (leakage)
leakage_cols = [
    'Mã SV',
    'Lớp TN',
    'Đợt xét TN',
    'Hạng tốt nghiệp',
    'Điểm TBTL TN',
    'Tổng số TCTL',
    'GDTC',
    'GDQP&AN',
    'CĐR Ngoại ngữ',
    'Chuẩn CNTT',
    'CĐR CTĐT',
    'Tốt nghiệp sớm',
    'Tốt nghiệp/ Chưa tốt nghiệp',
    'Thực tế',
    'Target',
    'Điểm Năm 1',
    'Điểm Năm 2',
    'Điểm Năm 3',
]

feature_cols = [c for c in df.columns if c not in leakage_cols]
num_cols = [c for c in feature_cols if df[c].dtype in ['float64', 'int64']]
cat_cols = [c for c in feature_cols if df[c].dtype == 'object']

# 2. CHIA TẬP TRAIN (70%) - TEST (30%)
X = df[feature_cols]
y = df['Target']
X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X, y, df.index, test_size=0.3, random_state=42, stratify=y
)

# 3. XÂY DỰNG VÀ HUẤN LUYỆN PIPELINE ANN
preprocessor = ColumnTransformer(
    transformers=[
        (
            'num',
            Pipeline(
                [
                    ('imputer', SimpleImputer(strategy='median')),
                    ('scaler', StandardScaler()),
                ]
            ),
            num_cols,
        ),
        (
            'cat',
            Pipeline(
                [
                    ('imputer', SimpleImputer(strategy='most_frequent')),
                    (
                        'encoder',
                        OneHotEncoder(
                            handle_unknown='ignore', sparse_output=False
                        ),
                    ),
                ]
            ),
            cat_cols,
        ),
    ]
)

model_ann = Pipeline(
    steps=[
        ('preprocessor', preprocessor),
        (
            'classifier',
            MLPClassifier(
                hidden_layer_sizes=(32, 16),
                activation='relu',
                solver='adam',
                max_iter=500,
                random_state=42,
            ),
        ),
    ]
)

model_ann.fit(X_train, y_train)

# Dự đoán trên toàn bộ tập và tập test
pred_all = model_ann.predict(X)
prob_all = model_ann.predict_proba(X)  # [prob_khong_tn, prob_tn]

df['Dự đoán'] = [
    'Tốt nghiệp' if p == 1 else 'Không tốt nghiệp' for p in pred_all
]
df['XS Không tốt nghiệp (%)'] = np.round(prob_all[:, 0] * 100, 2)
df['XS Tốt nghiệp (%)'] = np.round(prob_all[:, 1] * 100, 2)
df['Kết quả'] = np.where(df['Thực tế'] == df['Dự đoán'], 'Đúng', 'Lệch')
df['Vai trò'] = ['Test (Kiểm thử)' if i in idx_test else 'Train (Huấn luyện)' for i in df.index]

# 4. TÍNH TOÁN CÁC CHỈ SỐ THỐNG KÊ CHO SHEET TỔNG QUAN
test_sub = df.loc[idx_test]
total_sv = len(df)
n_train, n_test = len(idx_train), len(idx_test)

acc_test = accuracy_score(test_sub['Target'], (test_sub['Dự đoán'] == 'Tốt nghiệp').astype(int))
recall_tn = recall_score(test_sub['Target'], (test_sub['Dự đoán'] == 'Tốt nghiệp').astype(int), pos_label=1)
recall_ktn = recall_score(test_sub['Target'], (test_sub['Dự đoán'] == 'Tốt nghiệp').astype(int), pos_label=0)
macro_f1 = f1_score(test_sub['Target'], (test_sub['Dự đoán'] == 'Tốt nghiệp').astype(int), average='macro')

so_dung_test = (test_sub['Kết quả'] == 'Đúng').sum()
so_lech_test = (test_sub['Kết quả'] == 'Lệch').sum()
tn_dung = ((test_sub['Thực tế'] == 'Tốt nghiệp') & (test_sub['Kết quả'] == 'Đúng')).sum()
tn_tong = (test_sub['Thực tế'] == 'Tốt nghiệp').sum()
ktn_dung = ((test_sub['Thực tế'] == 'Không tốt nghiệp') & (test_sub['Kết quả'] == 'Đúng')).sum()
ktn_tong = (test_sub['Thực tế'] == 'Không tốt nghiệp').sum()

# 5. KHỞI TẠO FILE EXCEL VÀ ĐỊNH DẠNG THEO MẪU ANN_3.XLSX
wb = openpyxl.Workbook()

# Style definitions
header_fill = PatternFill(start_color='DCE6F1', end_color='DCE6F1', fill_type='solid')
font_title = Font(name='Calibri', size=13, bold=True, color='000000')
font_sub = Font(name='Calibri', size=11, italic=True, color='333333')
font_header = Font(name='Calibri', size=11, bold=True, color='000000')
font_bold = Font(name='Calibri', size=11, bold=True, color='000000')
font_normal = Font(name='Calibri', size=11, color='000000')
font_correct = Font(name='Calibri', size=11, bold=True, color='008000')  # Xanh cho Đúng
font_wrong = Font(name='Calibri', size=11, bold=True, color='CC0000')    # Đỏ cho Lệch

align_center = Alignment(horizontal='center', vertical='center')
align_left = Alignment(horizontal='left', vertical='center')
align_right = Alignment(horizontal='right', vertical='center')

thin_side = Side(border_style='thin', color='BFBFBF')
border_all = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

# --- SHEET 1: Tong_Quan_Ket_Qua ---
ws1 = wb.active
ws1.title = 'Tong_Quan_Ket_Qua'

# Title rows
ws1['B2'] = 'BÁO CÁO DỰ ĐOÁN TIẾN ĐỘ TỐT NGHIỆP SINH VIÊN (THUẬT TOÁN ANN)'
ws1['B2'].font = font_title
ws1['B3'] = 'Mô hình: ANN (32-16) | Chia mẫu: 70% Train - 30% Test | Quy ước: Đúng hạn + Sớm = Tốt nghiệp, Muộn = Không tốt nghiệp'
ws1['B3'].font = font_sub

# Bảng 1: Thống kê số lượng & Chỉ số chính
t1_headers = ['Tổng số SV', 'Tỷ lệ Train/Test', 'Số SV Train (70%)', 'Số SV Test (30%)', 'Accuracy Test (%)', 'Recall Tốt nghiệp (%)', 'Macro F1 (%)']
for col_idx, h in enumerate(t1_headers, start=2):
    cell = ws1.cell(5, col_idx, h)
    cell.font = font_header
    cell.fill = header_fill
    cell.alignment = align_center
    cell.border = border_all

t1_values = [total_sv, '70% - 30%', n_train, n_test, f'{acc_test*100:.2f}%', f'{recall_tn*100:.2f}%', f'{macro_f1*100:.2f}%']
for col_idx, v in enumerate(t1_values, start=2):
    cell = ws1.cell(6, col_idx, v)
    cell.font = font_bold
    cell.alignment = align_center
    cell.border = border_all

# Bảng 2: Chi tiết tỷ lệ % đúng
ws1.cell(8, 2, 'BẢNG TỔNG HỢP TỶ LỆ DỰ ĐOÁN ĐÚNG TRÊN TẬP KIỂM THỬ (TEST 30%)').font = font_title

t2_headers = ['Chỉ số đánh giá', 'Số lượng sinh viên', 'Tỷ lệ % đạt được', 'Đánh giá / Ý nghĩa']
for col_idx, h in enumerate(t2_headers, start=2):
    cell = ws1.cell(9, col_idx, h)
    cell.font = font_header
    cell.fill = header_fill
    cell.alignment = align_center
    cell.border = border_all

t2_data = [
    ['Độ chính xác tổng thể (Accuracy)', f'{so_dung_test}/{n_test} sinh viên', f'{acc_test*100:.2f}%', 'Tỷ lệ SV được mô hình dự đoán hoàn toàn chính xác'],
    ['Số lượng sinh viên đoán Đúng', f'{so_dung_test} sinh viên', f'{(so_dung_test/n_test)*100:.2f}%', 'Dự đoán khớp hoàn toàn với thực tế'],
    ['Số lượng sinh viên dự đoán Lệch', f'{so_lech_test} sinh viên', f'{(so_lech_test/n_test)*100:.2f}%', 'Sinh viên bị mô hình dự đoán nhầm lớp'],
    ['Độ nhạy bắt lớp Tốt nghiệp (Recall TN)', f'{tn_dung}/{tn_tong} sinh viên', f'{recall_tn*100:.2f}%', 'Khả năng nhận diện đúng SV tốt nghiệp đúng hạn hoặc sớm'],
    ['Độ nhạy bắt lớp Không tốt nghiệp (Recall Muộn)', f'{ktn_dung}/{ktn_tong} sinh viên', f'{recall_ktn*100:.2f}%', 'Khả năng phát hiện sớm các sinh viên có nguy cơ tốt nghiệp muộn'],
    ['Macro F1-Score', '-', f'{macro_f1*100:.2f}%', 'Độ cân bằng hài hòa giữa độ chính xác và độ nhạy của 2 lớp']
]

for row_idx, r in enumerate(t2_data, start=10):
    for col_idx, val in enumerate(r, start=2):
        cell = ws1.cell(row_idx, col_idx, val)
        cell.font = font_bold if col_idx in [3, 4] else font_normal
        cell.alignment = align_center if col_idx in [3, 4] else align_left
        cell.border = border_all

# Auto-fit columns ws1
for c in range(2, 9):
    col_letter = get_column_letter(c)
    ws1.column_dimensions[col_letter].width = 24

# --- FUNCTION TẠO SHEET CHI TIẾT ---
def write_detail_sheet(ws, sub_df, is_test_only=False):
    headers = ['STT', 'Mã SV']
    if not is_test_only:
        headers.append('Vai trò')
    headers.extend(['Điểm Năm 1', 'Điểm Năm 2', 'Điểm Năm 3', 'Thực tế', 'Dự đoán', 'XS Không tốt nghiệp (%)', 'XS Tốt nghiệp (%)', 'Kết quả'])
    
    # Headers
    for col_idx, h in enumerate(headers, start=2):
        cell = ws.cell(5, col_idx, h)
        cell.font = font_header
        cell.fill = header_fill
        cell.alignment = align_center
        cell.border = border_all
        
    for row_idx, (_, row) in enumerate(sub_df.iterrows(), start=6):
        vals = [row_idx - 5, row['Mã SV']]
        if not is_test_only:
            vals.append(row['Vai trò'])
        vals.extend([
            row['Điểm Năm 1'], row['Điểm Năm 2'], row['Điểm Năm 3'],
            row['Thực tế'], row['Dự đoán'],
            row['XS Không tốt nghiệp (%)'], row['XS Tốt nghiệp (%)'],
            row['Kết quả']
        ])
        
        for col_idx, val in enumerate(vals, start=2):
            cell = ws.cell(row_idx, col_idx, val)
            cell.font = font_normal
            cell.alignment = align_center
            cell.border = border_all
            
            # Format riêng cột Kết quả Đúng/Lệch
            if col_idx == len(vals) + 1:
                cell.font = font_correct if val == 'Đúng' else font_wrong

    # Auto fit width
    for col_idx in range(2, len(headers) + 2):
        col_letter = get_column_letter(col_idx)
        ws.column_dimensions[col_letter].width = 16

# --- SHEET 2: Tap_Kiem_Thu_Test ---
ws2 = wb.create_sheet('Tap_Kiem_Thu_Test')
ws2['B2'] = 'KẾT QUẢ DỰ ĐOÁN TRÊN TẬP KIỂM THỬ (TEST DATA - 30%)'
ws2['B2'].font = font_title
write_detail_sheet(ws2, test_sub, is_test_only=True)

# --- SHEET 3: Toan_Bo_Du_Lieu_Train_Test ---
ws3 = wb.create_sheet('Toan_Bo_Du_Lieu_Train_Test')
ws3['B2'] = 'TOÀN BỘ DỮ LIỆU SINH VIÊN KÈM KẾT QUẢ DỰ ĐOÁN (TRAIN & TEST)'
ws3['B2'].font = font_title
write_detail_sheet(ws3, df, is_test_only=False)

# Lưu file kết quả
out_file = 'Ket_qua_Du_doan_ANN_Tot_nghiep_Chuan.xlsx'
wb.save(out_file)
print(f"Đã tạo thành công file: {out_file}")