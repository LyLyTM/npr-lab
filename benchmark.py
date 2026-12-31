"""6 bảng số liệu từ các con số abstract đã in (arXiv:2612.47496)."""
from fractions import Fraction as F
import npr_lab as m

print("Bảng 1: AUC 567 nhãn")
gap, cut = m.auc_gap()
print(f"  .900 vs .868 chênh {float(gap):.3f}, cắt (1-AUC) {float(cut)*100:.2f}%, "
      f"dải làm tròn [{float(m.auc_rounding_band()[0]):.3f}; {float(m.auc_rounding_band()[1]):.3f}]")
print(f"  tổng chênh theo nhãn = {float(m.macro_sum_gap()):.3f} điểm-nhãn trên 567 nhãn")

print("Bảng 2: token")
remain, saved = m.token_remaining()
print(f"  ít hơn 2,3x -> còn {float(remain)*100:.2f}%, tiết kiệm {float(saved)*100:.2f}%")
print(f"  mô hình K*D+S vs D+2S ép S/D = {float(m.implied_label_doc_ratio()):.1f}")

print("Bảng 3: F1 tại 567 nhãn")
rel, cal_gen, raw_gen = m.f1_ratios()
print(f"  .144 -> .232 (+{float(rel)*100:.2f}% tương đối); so danh sách sinh .079: "
      f"chưa hiệu chuẩn {float(raw_gen):.3f}x, đã hiệu chuẩn {float(cal_gen):.3f}x")
print(f"  F1 .232 ép precision và recall đều >= {float(m.f1_component_floor()):.4f}")

print("Bảng 4: hiệu chuẩn 20 tài liệu x 567 nhãn =", m.calib_label_decisions(), "quyết định nhãn")
for p in (0.01, 0.05, 0.10, 0.20):
    print(f"  prevalence {p:.0%}: dương tính kỳ vọng/nhãn {20*p:.1f}, "
          f"P(nhãn không dương tính) {m.prob_label_no_positive(p)*100:.1f}%")

print("Bảng 5: 7 tập nhãn 11-567 (dải gấp %.1fx)" % (567 / 11))
print(f"  thắng cả 7 tập (nếu thắng tuyệt đối) sign p = {float(m.sign_test_all_wins(7)):.4f}; "
      "'as well as or better' không cho số hòa/thua, 6 tập còn lại 0 con số")

print("Bảng 6: thứ không khôi phục được từ abstract")
print("  n test từng tập, prevalence, precision/recall, ngưỡng đã hiệu chuẩn,")
print("  CI của AUC/F1, số token tuyệt đối và cách đếm, điểm 4 biến thể prefill")
