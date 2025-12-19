from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from bank_churn.config import ProjectPaths
from bank_churn.preprocessing.features import FeatureSpec


@dataclass(frozen=True, slots=True)
class EdaSummaryArtifact:
    n_rows: int
    n_cols: int
    churn_rate: float
    missing_by_column: dict[str, int]


@dataclass(frozen=True, slots=True)
class LogisticMetricsArtifact:
    roc_auc: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    confusion_matrix: list[list[int]]


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_eda_summary(path: Path) -> EdaSummaryArtifact:
    data = _read_json(path)
    return EdaSummaryArtifact(
        n_rows=int(data["n_rows"]),
        n_cols=int(data["n_cols"]),
        churn_rate=float(data["churn_rate"]),
        missing_by_column={str(k): int(v) for k, v in dict(data["missing_by_column"]).items()},
    )


def load_logistic_metrics(path: Path) -> LogisticMetricsArtifact:
    data = _read_json(path)
    return LogisticMetricsArtifact(
        roc_auc=float(data["roc_auc"]),
        accuracy=float(data["accuracy"]),
        precision=float(data["precision"]),
        recall=float(data["recall"]),
        f1=float(data["f1"]),
        confusion_matrix=[list(map(int, row)) for row in data["confusion_matrix"]],
    )


def _maybe_image_md(project_root: Path, image_rel_path: str, caption: str) -> str:
    image_path = project_root / image_rel_path
    if not image_path.exists():
        return ""
    return f"![{caption}]({image_rel_path})\n"


def generate_project_report_markdown(
    *,
    paths: ProjectPaths,
    eda_summary: EdaSummaryArtifact | None,
    logistic_metrics: LogisticMetricsArtifact | None,
    odds_ratio_table: pd.DataFrame | None,
) -> str:
    lines: list[str] = []
    lines.append("> **Lưu ý**: Đây là báo cáo **tổng hợp (summary)** và được **tự sinh (auto-generated)** từ các artifacts trong `outputs/` và `figures/`.")
    lines.append("> - Không khuyến nghị sửa tay file này; hãy chạy `python scripts/run_pipeline.py` hoặc `python scripts/generate_project_report.py` để cập nhật.")
    lines.append("> - Báo cáo luận văn chi tiết: `report/PROJECT_REPORT_FULL.md`.")
    lines.append("")
    lines.append("## Bank Customer Churn — Statistical Analysis Report (Báo cáo phân tích thống kê)")
    lines.append("")

    # ---------- 1) Abstract ----------
    lines.append("### 1) Abstract (Tóm tắt)")
    lines.append(
        "Báo cáo này phân tích churn (khách hàng rời bỏ) dựa trên dataset `Churn_Modelling.csv` và xây dựng mô hình Logistic Regression (hồi quy logistic) để dự đoán churn, đồng thời diễn giải các yếu tố ảnh hưởng bằng Odds Ratio (tỷ số odds)."
    )
    if eda_summary is not None:
        lines.append(
            f"Dữ liệu gồm {eda_summary.n_rows:,} quan sát, tỷ lệ churn {eda_summary.churn_rate:.2%}."
        )
    if logistic_metrics is not None:
        lines.append(
            f"Mô hình đạt ROC AUC={logistic_metrics.roc_auc:.3f} và Recall={logistic_metrics.recall:.3f} trên test set."
        )
    lines.append("")

    # ---------- 2) Problem ----------
    lines.append("### 2) Problem Statement (Phát biểu bài toán)")
    lines.append("- **Bài toán**: dự đoán `Exited` (1 = churn, 0 = không churn).")
    lines.append("- **Mục tiêu**: (i) dự báo churn, (ii) giải thích biến nào làm tăng/giảm churn để đề xuất can thiệp.")
    lines.append("")

    # ---------- 3) Data ----------
    lines.append("### 3) Dataset (Dữ liệu)")
    lines.append("- **Nguồn**: `data/Churn_Modelling.csv`")
    feature_spec = FeatureSpec()
    lines.append(f"- **Target (biến mục tiêu)**: `{feature_spec.target_column}`")
    lines.append(f"- **ID columns (loại bỏ khỏi mô hình)**: {', '.join(feature_spec.id_columns)}")
    lines.append(f"- **Categorical features (biến phân loại)**: {', '.join(feature_spec.categorical_columns)}")
    lines.append(f"- **Numeric features (biến số)**: {', '.join(feature_spec.numeric_columns)}")
    if eda_summary is not None:
        missing_total = sum(eda_summary.missing_by_column.values())
        lines.append(f"- **Kích thước**: {eda_summary.n_rows:,} dòng, {eda_summary.n_cols} cột")
        lines.append(f"- **Tỷ lệ churn (class imbalance - mất cân bằng lớp)**: {eda_summary.churn_rate:.2%}")
        lines.append(f"- **Missing values (thiếu dữ liệu)**: {missing_total:,} ô")
    lines.append("- **Artifacts**: `outputs/eda_summary.json`")
    lines.append("")

    # ---------- 4) EDA ----------
    lines.append("### 4) EDA (Exploratory Data Analysis - phân tích khám phá)")
    lines.append("Các artefact EDA:")
    lines.append("- `outputs/churn_rate_by_Gender.csv`, `outputs/churn_rate_by_Geography.csv`")
    lines.append("- Biểu đồ trong `figures/` (churn rate theo nhóm + phân phối biến số theo churn)")
    lines.append("")
    for rel_path, caption in (
        ("figures/churn_rate_by_Gender.png", "Churn rate by Gender"),
        ("figures/churn_rate_by_Geography.png", "Churn rate by Geography"),
        ("figures/dist_Age_by_churn.png", "Distribution of Age by churn"),
        ("figures/dist_Balance_by_churn.png", "Distribution of Balance by churn"),
        ("figures/dist_CreditScore_by_churn.png", "Distribution of CreditScore by churn"),
        ("figures/dist_EstimatedSalary_by_churn.png", "Distribution of EstimatedSalary by churn"),
    ):
        img = _maybe_image_md(paths.project_root, rel_path, caption)
        if img:
            lines.append(img.rstrip("\n"))
            lines.append("")
    lines.append("")

    # ---------- 5) Preprocessing & design ----------
    lines.append("### 5) Preprocessing & Experimental Design (Tiền xử lý & thiết kế thí nghiệm)")
    if eda_summary is not None:
        n_total = int(eda_summary.n_rows)
        n_test = int(round(n_total * 0.2))
        n_train = n_total - n_test
        lines.append(
            f"- **Train/Test split**: stratified 80/20 → train={n_train:,}, test={n_test:,} (chia có phân tầng theo churn)."
        )
    else:
        lines.append("- **Train/Test split**: stratified 80/20 (chia có phân tầng theo churn).")
    lines.append("- **Categorical**: OneHotEncoder (mã hoá one-hot) trong sklearn pipeline.")
    lines.append("- **Numeric**: StandardScaler (chuẩn hoá) để ổn định huấn luyện logistic có regularization.")
    lines.append("- **Imbalance handling**: `class_weight='balanced'` (cân bằng trọng số lớp) trong Logistic Regression.")
    lines.append("- **Decision threshold**: mặc định 0.5 (có thể tối ưu theo recall/precision tuỳ nghiệp vụ).")
    lines.append("- **Random seed**: `random_state=42` để tái lập.")
    lines.append("")

    # ---------- 6) Model ----------
    lines.append("### 6) Model (Mô hình)")
    lines.append(
        "Mô hình chính: Logistic Regression (hồi quy logistic) trong sklearn pipeline."
    )
    lines.append("- **Thiết lập**: solver=`liblinear`, penalty=`l2`, C=1.0, max_iter=2000.")
    lines.append("- **Artifacts**: `outputs/logistic_pipeline.joblib`, `outputs/logistic_metrics.json`")
    lines.append(
        "- Ghi chú: `outputs/logistic_pipeline.joblib` là binary artifact (file nhị phân) và thường được `.gitignore` để repo gọn; có thể tái tạo bằng `python scripts/run_pipeline.py`."
    )
    lines.append("")

    # ---------- 7) Evaluation ----------
    lines.append("### 7) Evaluation (Đánh giá)")
    if logistic_metrics is not None:
        tn, fp = logistic_metrics.confusion_matrix[0]
        fn, tp = logistic_metrics.confusion_matrix[1]
        lines.append("Kết quả trên test set:")
        lines.append(f"- **ROC AUC**: {logistic_metrics.roc_auc:.3f}")
        lines.append(f"- **Accuracy**: {logistic_metrics.accuracy:.3f}")
        lines.append(f"- **Precision**: {logistic_metrics.precision:.3f}")
        lines.append(f"- **Recall**: {logistic_metrics.recall:.3f}")
        lines.append(f"- **F1**: {logistic_metrics.f1:.3f}")
        lines.append(
            f"- **Confusion Matrix**: TN={tn}, FP={fp}, FN={fn}, TP={tp}"
        )
        lines.append("")
        lines.append("Diễn giải (interpretation - diễn giải):")
        lines.append(
            "- Recall cao giúp bắt được nhiều khách có khả năng churn (giảm FN), nhưng Precision thấp đồng nghĩa có nhiều cảnh báo nhầm (FP)."
        )
        lines.append(
            "- Có thể tối ưu threshold hoặc dùng cost-sensitive tuning (tối ưu theo chi phí) tuỳ nghiệp vụ giữ chân."
        )
    else:
        lines.append("Chưa nạp được metrics từ `outputs/logistic_metrics.json`.")
    lines.append("")
    roc_img = _maybe_image_md(paths.project_root, "figures/roc_curve.png", "ROC Curve")
    if roc_img:
        lines.append(roc_img.rstrip("\n"))
        lines.append("")
    cm_img = _maybe_image_md(paths.project_root, "figures/confusion_matrix.png", "Confusion Matrix")
    if cm_img:
        lines.append(cm_img.rstrip("\n"))
        lines.append("")
    lines.append("")

    # ---------- 8) Statistical inference (OR) ----------
    lines.append("### 8) Statistical Inference (Suy luận thống kê) bằng Odds Ratio")
    lines.append("- `outputs/odds_ratio_table.csv`: OR + 95% CI + p-value")
    lines.append("- `outputs/logit_summary.txt`: thống kê mô hình Logit (statsmodels)")
    lines.append("- `outputs/odds_ratio_analysis.txt`: báo cáo diễn giải OR (data-driven)")
    lines.append("")
    forest_img = _maybe_image_md(
        paths.project_root, "figures/forest_plot_odds_ratio.png", "Forest plot Odds Ratio"
    )
    if forest_img:
        lines.append(forest_img.rstrip("\n"))
        lines.append("")

    lines.append("Ghi chú quan trọng về baseline (nhóm tham chiếu):")
    lines.append(
        "- Với statsmodels, categorical được dummy hoá bằng `get_dummies(..., drop_first=True)` nên mỗi biến dummy (ví dụ `Geography_Germany`) được hiểu **so với nhóm baseline** (nhóm bị drop, thường là category đầu tiên theo thứ tự)."
    )
    lines.append("")

    if odds_ratio_table is not None and not odds_ratio_table.empty:
        lines.append("Tiêu chí đọc nhanh ý nghĩa thống kê:")
        lines.append("- **Có ý nghĩa** khi p-value < 0.05 và 95% CI **không** chứa 1.")
        lines.append("- **Hiệu ứng**: OR>1 (tăng odds churn), OR<1 (giảm odds churn).")
        lines.append("")
        top = (
            odds_ratio_table[odds_ratio_table["feature"] != "const"]
            .sort_values("p_value")
            .head(10)
        )
        lines.append("Top biến theo p-value (nhỏ nhất):")
        lines.append("")
        lines.append("| feature | odds_ratio | ci_lower | ci_upper | p_value |")
        lines.append("|---|---:|---:|---:|---:|")
        for _, row in top.iterrows():
            lines.append(
                f"| {row['feature']} | {row['odds_ratio']:.4f} | {row['ci_lower']:.4f} | {row['ci_upper']:.4f} | {row['p_value']:.2e} |"
            )
        lines.append("")
        lines.append("Diễn giải ngắn (interpretation - diễn giải):")
        lines.append("- **Age**: OR>1 → tuổi tăng làm odds churn tăng (theo 1 năm).")
        lines.append("- **IsActiveMember**: OR<1 → khách active giảm odds churn mạnh.")
        lines.append("- **Geography_Germany**: OR>1 → nhóm Germany có odds churn cao hơn baseline của Geography.")
        lines.append("- **Gender_Male**: OR<1 → nhóm Male có odds churn thấp hơn baseline của Gender.")
        lines.append("")
    else:
        lines.append("Chưa nạp được OR table từ `outputs/odds_ratio_table.csv`.")
        lines.append("")

    # ---------- 9) Discussion & limitations ----------
    lines.append("### 9) Discussion & Limitations (Thảo luận & hạn chế)")
    lines.append("- **Effect size scaling (tỉ lệ hoá hiệu ứng)**: OR của biến liên tục là theo 1 đơn vị; với `Balance`/`EstimatedSalary`, cần rescale (ví dụ theo 10k/100k) để diễn giải thực tiễn.")
    lines.append("- **Causality (nhân quả)**: OR/Logit chỉ phản ánh liên hệ thống kê, không khẳng định nhân quả (có thể có confounding - biến nhiễu).")
    lines.append("- **Model assumptions (giả định)**: tuyến tính trên log-odds; có thể bị ảnh hưởng bởi outliers và tương tác biến (interaction).")
    lines.append("- **Threshold**: dùng 0.5 là mặc định; trong churn thường ưu tiên recall (giảm FN) tuỳ chi phí.")
    lines.append("")

    # ---------- 10) Conclusion & recommendations ----------
    lines.append("### 10) Conclusion & Recommendations (Kết luận & khuyến nghị)")
    lines.append("Kết luận (data-driven - dựa trên dữ liệu):")
    if logistic_metrics is not None:
        lines.append(
            f"- Mô hình Logistic đạt ROC AUC={logistic_metrics.roc_auc:.3f}, Recall={logistic_metrics.recall:.3f} trên test set."
        )
    lines.append("Khuyến nghị hành động (actionable - có thể hành động):")
    lines.append("- Tập trung tăng **IsActiveMember** (tăng tương tác/giao dịch) vì đây thường là yếu tố bảo vệ mạnh.")
    lines.append("- Thiết kế chương trình giữ chân theo **Age** (nhóm tuổi cao) nếu EDA/OR cho thấy rủi ro cao.")
    lines.append("- Phân tích riêng theo **Geography** (ví dụ Germany) để tìm nguyên nhân churn đặc thù vùng.")
    lines.append("")

    # ---------- 11) Reproducibility ----------
    lines.append("### 11) Reproducibility (Tái lập)")
    lines.append("Chạy end-to-end pipeline:")
    lines.append("")
    lines.append("```bash")
    lines.append("python scripts/run_pipeline.py")
    lines.append("```")
    lines.append("")
    lines.append("Artifacts chính tạo ra:")
    lines.append("- `outputs/eda_summary.json`, `outputs/logistic_metrics.json`, `outputs/logistic_pipeline.joblib`")
    lines.append("- `outputs/odds_ratio_table.csv`, `outputs/logit_summary.txt`, `outputs/odds_ratio_analysis.txt`")
    lines.append("- `PROJECT_REPORT.md`, và toàn bộ hình trong `figures/`")
    lines.append("")
    lines.append("Sinh lại report nhanh (không train lại):")
    lines.append("")
    lines.append("```bash")
    lines.append("python scripts/generate_project_report.py")
    lines.append("```")
    lines.append("")

    # Keep markdown formatting stable: collapse >2 consecutive blank lines to 2.
    cleaned: list[str] = []
    blank_run = 0
    for ln in lines:
        if ln.strip() == "":
            blank_run += 1
            if blank_run <= 2:
                cleaned.append("")
            continue
        blank_run = 0
        cleaned.append(ln)

    return "\n".join(cleaned).rstrip() + "\n"


def write_project_report(paths: ProjectPaths, output_path: Path | None = None) -> Path:
    """Sinh `PROJECT_REPORT.md` từ artifacts hiện có (không train lại)."""
    output = output_path or (paths.project_root / "PROJECT_REPORT.md")

    eda_summary_path = paths.outputs_dir / "eda_summary.json"
    logistic_metrics_path = paths.outputs_dir / "logistic_metrics.json"
    odds_ratio_table_path = paths.outputs_dir / "odds_ratio_table.csv"

    eda_summary = load_eda_summary(eda_summary_path) if eda_summary_path.exists() else None
    logistic_metrics = (
        load_logistic_metrics(logistic_metrics_path)
        if logistic_metrics_path.exists()
        else None
    )
    odds_ratio_table = (
        pd.read_csv(odds_ratio_table_path) if odds_ratio_table_path.exists() else None
    )

    md = generate_project_report_markdown(
        paths=paths,
        eda_summary=eda_summary,
        logistic_metrics=logistic_metrics,
        odds_ratio_table=odds_ratio_table,
    )
    output.write_text(md, encoding="utf-8")
    return output


