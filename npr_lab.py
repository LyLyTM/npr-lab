"""Kiểm chứng số liệu abstract NPR (arXiv:2612.47496) bằng Fraction chính xác.

Abstract in: 7 tập nhãn 11-567 nhãn, Qwen3.6-35B-A3B; tại 567 nhãn macro AUC
.900 (NPR) vs .868 (K prompt riêng từng nhãn) với token ít hơn 2,3x; hiệu
chuẩn ngưỡng trên 20 tài liệu nâng F1 tại 567 nhãn .144 -> .232, danh sách
nhãn sinh ra .079. Không in: n tài liệu test từng tập, prevalence, precision/
recall, giá trị ngưỡng, CI, AUC 6 tập còn lại, số token tuyệt đối.
"""
from fractions import Fraction as F

AUC_NPR, AUC_K = F(900, 1000), F(868, 1000)
LABELS = 567
F1_RAW, F1_CAL, F1_GEN = F(144, 1000), F(232, 1000), F(79, 1000)
CAL_DOCS = 20


def auc_gap():
    """Chênh AUC tuyệt đối và mức cắt phần (1-AUC)."""
    return AUC_NPR - AUC_K, 1 - (1 - AUC_NPR) / (1 - AUC_K)


def auc_rounding_band():
    """Dải chênh thật tương thích làm tròn 3 chữ số thập phân."""
    lo = (AUC_NPR - F(1, 2000)) - (AUC_K + F(1, 2000))
    hi = (AUC_NPR + F(1, 2000)) - (AUC_K - F(1, 2000))
    return lo, hi


def macro_sum_gap(labels=LABELS):
    """Macro AUC chênh d trên L nhãn = tổng chênh AUC từng nhãn d*L."""
    return (AUC_NPR - AUC_K) * labels


def token_remaining(ratio=F(23, 10)):
    """'Ít hơn 2,3x token' -> còn 1/2,3, tiết kiệm phần còn lại."""
    return 1 / ratio, 1 - 1 / ratio


def implied_label_doc_ratio(k=LABELS, ratio=F(23, 10)):
    """Mô hình token: K prompt riêng = K*D + S (D=tài liệu+hướng dẫn mỗi
    prompt, S=tổng token tên nhãn); NPR = D + 2S (danh sách nhãn + dòng trả
    lời lặp lại tên nhãn). Tỉ số in ra ép S/D = (K-ratio)/(2*ratio-1)."""
    return (F(k) - ratio) / (2 * ratio - 1)


def f1_ratios():
    return (F1_CAL - F1_RAW) / F1_RAW, F1_CAL / F1_GEN, F1_RAW / F1_GEN


def f1_component_floor(f1=F1_CAL):
    """F1 = 2PR/(P+R) ép cả P và R >= F1/(2-F1) (khi phía kia = 1)."""
    return f1 / (2 - f1)


def calib_label_decisions():
    return CAL_DOCS * LABELS


def prob_label_no_positive(prevalence, docs=CAL_DOCS):
    """Xác suất một nhãn không có dương tính nào trong tập hiệu chuẩn."""
    return (1 - prevalence) ** docs


def expected_positives_per_label(prevalence, docs=CAL_DOCS):
    return prevalence * docs


def sign_test_all_wins(n):
    return F(1, 2 ** n)


if __name__ == "__main__":
    print("auc_gap", auc_gap(), "macro_sum", macro_sum_gap())
    print("token", token_remaining(), "S/D", implied_label_doc_ratio())
    print("f1", f1_ratios(), "floor", f1_component_floor())
