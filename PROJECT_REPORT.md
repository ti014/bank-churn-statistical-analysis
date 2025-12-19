> **Lưu ý**: Đây là báo cáo **tổng hợp (summary)** và được **tự sinh (auto-generated)** từ các artifacts trong `outputs/` và `figures/`.
> - Không khuyến nghị sửa tay file này; hãy chạy `python scripts/run_pipeline.py` hoặc `python scripts/generate_project_report.py` để cập nhật.
> - Báo cáo luận văn chi tiết: `report/PROJECT_REPORT_FULL.md`.

## Bank Customer Churn — Statistical Analysis Report (Báo cáo phân tích thống kê)

### 1) Abstract (Tóm tắt)
Báo cáo này phân tích churn (khách hàng rời bỏ) dựa trên dataset `Churn_Modelling.csv` và xây dựng mô hình Logistic Regression (hồi quy logistic) để dự đoán churn, đồng thời diễn giải các yếu tố ảnh hưởng bằng Odds Ratio (tỷ số odds).
Dữ liệu gồm 10,000 quan sát, tỷ lệ churn 20.37%.
Mô hình đạt ROC AUC=0.777 và Recall=0.700 trên test set.

### 2) Problem Statement (Phát biểu bài toán)
- **Bài toán**: dự đoán `Exited` (1 = churn, 0 = không churn).
- **Mục tiêu**: (i) dự báo churn, (ii) giải thích biến nào làm tăng/giảm churn để đề xuất can thiệp.

### 3) Dataset (Dữ liệu)
- **Nguồn**: `data/Churn_Modelling.csv`
- **Target (biến mục tiêu)**: `Exited`
- **ID columns (loại bỏ khỏi mô hình)**: RowNumber, CustomerId, Surname
- **Categorical features (biến phân loại)**: Geography, Gender
- **Numeric features (biến số)**: CreditScore, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary
- **Kích thước**: 10,000 dòng, 14 cột
- **Tỷ lệ churn (class imbalance - mất cân bằng lớp)**: 20.37%
- **Missing values (thiếu dữ liệu)**: 0 ô
- **Artifacts**: `outputs/eda_summary.json`

### 4) EDA (Exploratory Data Analysis - phân tích khám phá)
Các artefact EDA:
- `outputs/churn_rate_by_Gender.csv`, `outputs/churn_rate_by_Geography.csv`
- Biểu đồ trong `figures/` (churn rate theo nhóm + phân phối biến số theo churn)

![Churn rate by Gender](figures/churn_rate_by_Gender.png)

![Churn rate by Geography](figures/churn_rate_by_Geography.png)

![Distribution of Age by churn](figures/dist_Age_by_churn.png)

![Distribution of Balance by churn](figures/dist_Balance_by_churn.png)

![Distribution of CreditScore by churn](figures/dist_CreditScore_by_churn.png)

![Distribution of EstimatedSalary by churn](figures/dist_EstimatedSalary_by_churn.png)


### 5) Preprocessing & Experimental Design (Tiền xử lý & thiết kế thí nghiệm)
- **Train/Test split**: stratified 80/20 → train=8,000, test=2,000 (chia có phân tầng theo churn).
- **Categorical**: OneHotEncoder (mã hoá one-hot) trong sklearn pipeline.
- **Numeric**: StandardScaler (chuẩn hoá) để ổn định huấn luyện logistic có regularization.
- **Imbalance handling**: `class_weight='balanced'` (cân bằng trọng số lớp) trong Logistic Regression.
- **Decision threshold**: mặc định 0.5 (có thể tối ưu theo recall/precision tuỳ nghiệp vụ).
- **Random seed**: `random_state=42` để tái lập.

### 6) Model (Mô hình)
Mô hình chính: Logistic Regression (hồi quy logistic) trong sklearn pipeline.
- **Thiết lập**: solver=`liblinear`, penalty=`l2`, C=1.0, max_iter=2000.
- **Artifacts**: `outputs/logistic_pipeline.joblib`, `outputs/logistic_metrics.json`
- Ghi chú: `outputs/logistic_pipeline.joblib` là binary artifact (file nhị phân) và thường được `.gitignore` để repo gọn; có thể tái tạo bằng `python scripts/run_pipeline.py`.

### 7) Evaluation (Đánh giá)
Kết quả trên test set:
- **ROC AUC**: 0.777
- **Accuracy**: 0.714
- **Precision**: 0.387
- **Recall**: 0.700
- **F1**: 0.499
- **Confusion Matrix**: TN=1142, FP=451, FN=122, TP=285

Diễn giải (interpretation - diễn giải):
- Recall cao giúp bắt được nhiều khách có khả năng churn (giảm FN), nhưng Precision thấp đồng nghĩa có nhiều cảnh báo nhầm (FP).
- Có thể tối ưu threshold hoặc dùng cost-sensitive tuning (tối ưu theo chi phí) tuỳ nghiệp vụ giữ chân.

![ROC Curve](figures/roc_curve.png)

![Confusion Matrix](figures/confusion_matrix.png)


### 8) Statistical Inference (Suy luận thống kê) bằng Odds Ratio
- `outputs/odds_ratio_table.csv`: OR + 95% CI + p-value
- `outputs/logit_summary.txt`: thống kê mô hình Logit (statsmodels)
- `outputs/odds_ratio_analysis.txt`: báo cáo diễn giải OR (data-driven)

![Forest plot Odds Ratio](figures/forest_plot_odds_ratio.png)

Ghi chú quan trọng về baseline (nhóm tham chiếu):
- Với statsmodels, categorical được dummy hoá bằng `get_dummies(..., drop_first=True)` nên mỗi biến dummy (ví dụ `Geography_Germany`) được hiểu **so với nhóm baseline** (nhóm bị drop, thường là category đầu tiên theo thứ tự).

Tiêu chí đọc nhanh ý nghĩa thống kê:
- **Có ý nghĩa** khi p-value < 0.05 và 95% CI **không** chứa 1.
- **Hiệu ứng**: OR>1 (tăng odds churn), OR<1 (giảm odds churn).

Top biến theo p-value (nhỏ nhất):

| feature | odds_ratio | ci_lower | ci_upper | p_value |
|---|---:|---:|---:|---:|
| Age | 1.0754 | 1.0700 | 1.0809 | 2.52e-175 |
| IsActiveMember | 0.3411 | 0.3047 | 0.3820 | 1.43e-77 |
| Geography_Germany | 2.1700 | 1.9004 | 2.4778 | 2.41e-30 |
| Gender_Male | 0.5895 | 0.5298 | 0.6559 | 3.04e-22 |
| Balance | 1.0000 | 1.0000 | 1.0000 | 2.92e-07 |
| CreditScore | 0.9993 | 0.9988 | 0.9999 | 1.71e-02 |
| NumOfProducts | 0.9035 | 0.8237 | 0.9909 | 3.12e-02 |
| Tenure | 0.9842 | 0.9663 | 1.0024 | 8.82e-02 |
| EstimatedSalary | 1.0000 | 1.0000 | 1.0000 | 3.10e-01 |
| HasCrCard | 0.9563 | 0.8513 | 1.0743 | 4.52e-01 |

Diễn giải ngắn (interpretation - diễn giải):
- **Age**: OR>1 → tuổi tăng làm odds churn tăng (theo 1 năm).
- **IsActiveMember**: OR<1 → khách active giảm odds churn mạnh.
- **Geography_Germany**: OR>1 → nhóm Germany có odds churn cao hơn baseline của Geography.
- **Gender_Male**: OR<1 → nhóm Male có odds churn thấp hơn baseline của Gender.

### 9) Discussion & Limitations (Thảo luận & hạn chế)
- **Effect size scaling (tỉ lệ hoá hiệu ứng)**: OR của biến liên tục là theo 1 đơn vị; với `Balance`/`EstimatedSalary`, cần rescale (ví dụ theo 10k/100k) để diễn giải thực tiễn.
- **Causality (nhân quả)**: OR/Logit chỉ phản ánh liên hệ thống kê, không khẳng định nhân quả (có thể có confounding - biến nhiễu).
- **Model assumptions (giả định)**: tuyến tính trên log-odds; có thể bị ảnh hưởng bởi outliers và tương tác biến (interaction).
- **Threshold**: dùng 0.5 là mặc định; trong churn thường ưu tiên recall (giảm FN) tuỳ chi phí.

### 10) Conclusion & Recommendations (Kết luận & khuyến nghị)
Kết luận (data-driven - dựa trên dữ liệu):
- Mô hình Logistic đạt ROC AUC=0.777, Recall=0.700 trên test set.
Khuyến nghị hành động (actionable - có thể hành động):
- Tập trung tăng **IsActiveMember** (tăng tương tác/giao dịch) vì đây thường là yếu tố bảo vệ mạnh.
- Thiết kế chương trình giữ chân theo **Age** (nhóm tuổi cao) nếu EDA/OR cho thấy rủi ro cao.
- Phân tích riêng theo **Geography** (ví dụ Germany) để tìm nguyên nhân churn đặc thù vùng.

### 11) Reproducibility (Tái lập)
Chạy end-to-end pipeline:

```bash
python scripts/run_pipeline.py
```

Artifacts chính tạo ra:
- `outputs/eda_summary.json`, `outputs/logistic_metrics.json`, `outputs/logistic_pipeline.joblib`
- `outputs/odds_ratio_table.csv`, `outputs/logit_summary.txt`, `outputs/odds_ratio_analysis.txt`
- `PROJECT_REPORT.md`, và toàn bộ hình trong `figures/`

Sinh lại report nhanh (không train lại):

```bash
python scripts/generate_project_report.py
```
