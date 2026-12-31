# npr-lab — kiểm chứng số liệu abstract NPR

Kiểm chứng độc lập các con số trong abstract của **Answer Every Label at
Once: One-Pass Multi-Label Classification with a Pre-Filled Answer Sheet**
(Mariia Eremina, [arXiv:2612.47496](https://arxiv.org/abs/2612.47496), nộp
30/12/2026). Lab không chạy lại hệ gốc; nó quy đổi chính các con số abstract
đã in thành hệ quả kiểm tra được, bằng thư viện chuẩn Python thuần
(`Fraction` cho số hữu tỉ chính xác).

## Số liệu abstract đã in

- NPR (negative-prefilled readout): một forward pass, prompt liệt kê nhãn rồi
  nối một dòng "label: no" cho mỗi nhãn, đọc P(yes) tại mỗi dấu hai chấm.
  Qwen3.6-35B-A3B trên 7 tập nhãn (11–567 nhãn); NPR "matches" bản K-pass
  tương đương và "as well as or better" so K prompt riêng từng nhãn.
- Tại 567 nhãn: macro AUC **.900 vs .868**, token **ít hơn 2,3×**.
- Ngưỡng P ≥ 0.5 bảo thủ dần quá 100 nhãn; hiệu chuẩn ngưỡng trên **20 tài
  liệu** nâng F1 tại 567 nhãn **.144 → .232**; danh sách nhãn sinh ra **.079**.
- Abstract không in: n tài liệu test từng tập, prevalence, precision/recall,
  giá trị ngưỡng sau hiệu chuẩn, CI nào, AUC/F1 của 6 tập còn lại, số token
  tuyệt đối hay cách đếm token, điểm của 4 biến thể prefill
  ("no"/"unknown"/"?"/"yes").

## Phát hiện chính

1. **Chênh AUC .032 là cắt 24,24% phần (1−AUC)** (.100 vs .132), dải làm
   tròn 3 chữ số [.031; .033]. Nhưng macro trên 567 nhãn: tổng chênh theo
   nhãn là 18,144 điểm-nhãn — chênh có thể trải đều mọi nhãn (+.032 mỗi
   nhãn) hoặc dồn vào một thiểu số nhãn; nhãn nào thiếu dương tính/âm tính
   trong test bị loại khỏi macro hay không, abstract không nói, nên mẫu số
   macro thật không chắc là 567.
2. **"Ít hơn 2,3× token" chỉ còn 43,48%** (tiết kiệm 56,52%), trong khi số
   forward pass giảm 567×. Mô hình token đơn giản — K prompt riêng tốn
   K·D + S (D = tài liệu + hướng dẫn lặp mỗi prompt, S = tổng token tên
   nhãn), NPR tốn D + 2S (danh sách nhãn + dòng trả lời lặp tên nhãn) — thì
   tỉ số 2,3 ép S/D ≈ 156,9: hoặc tài liệu cực ngắn so với danh sách nhãn,
   hoặc cách đếm token loại phần lặp (prefix cache?) — abstract không cho
   token tuyệt đối hay cách đếm nên không phân biệt được. Chi phí attention
   của một prompt rất dài cũng không tỉ lệ với số token.
3. **F1 .144 → .232 là +61,11% tương đối** nhưng mức tuyệt đối vẫn thấp:
   F1 .232 ép precision và recall đều ≥ .1312 và ít nhất một phía ≤ .232
   (nếu P = R thì cả hai .232). AUC .900 đi cùng F1 .144 ở ngưỡng 0.5 cho
   thấy xếp hạng tốt nhưng hiệu chuẩn xác suất/ngưỡng lệch nặng; không có
   prevalence và precision/recall riêng nên không biết F1 thấp do bỏ sót hay
   do gắn cờ thừa. So danh sách sinh (.079): chưa hiệu chuẩn đã gấp 1,82×,
   đã hiệu chuẩn 2,94×.
4. **20 tài liệu hiệu chuẩn × 567 nhãn = 11.340 quyết định nhãn, nhưng
   dương tính theo nhãn thì thưa.** Prevalence 1% → kỳ vọng 0,2 dương
   tính/nhãn và 81,8% nhãn không có dương tính nào trong tập hiệu chuẩn;
   prevalence 5% → 1,0 và 35,8%; 10% → 2,0 và 12,2%. Ngưỡng riêng từng nhãn
   là không thể cho đa số nhãn ở prevalence thấp, nên gần như chắc là một
   ngưỡng toàn cục — abstract không nói rõ, cũng không in giá trị ngưỡng
   hay tập test có tách khỏi 20 tài liệu hiệu chuẩn không. Chọn ngưỡng tối
   ưu F1 trên 20 tài liệu còn chịu phương sai chọn lọc (selection) mà không
   CI nào đi kèm.
5. **"Matches / as well as or better" trên 7 tập không kèm số.** Thắng
   tuyệt đối cả 7 tập cho sign p = 1/128 ≈ .0078, nhưng "as well as" cho
   phép hòa và abstract chỉ in số của tập 567 nhãn; 6 tập còn lại (dải nhãn
   rộng gấp 51,5×, 11–567) không một con số AUC/F1 nào, và "matches K-pass"
   không có biên tương đương (equivalence margin) để kiểm.
6. **Biến thể prefill và mô hình nhỏ chỉ có kết luận chữ.** "no beats
   unknown/?/yes" và cascade false-yes ở mô hình nhỏ: 0 điểm số, 0 kích
   thước mô hình nhỏ, nên độ lớn hiệu ứng và điểm gãy theo kích thước không
   khôi phục được; chọn biến thể tốt nhất trong 4 trên cùng dữ liệu cũng
   không kèm hiệu chỉnh chọn lọc.

## Chạy

```bash
python3 -m unittest -v   # 12 test
python3 benchmark.py     # 6 bảng số liệu
```

## English summary

Independent audit of the NPR abstract (arXiv:2612.47496): macro AUC .900 vs
.868 at 567 labels is a .032 gap (24.24% cut in 1−AUC; 18.144 label-points
summed over labels, distribution and true macro denominator unknown), with
2.3× fewer tokens (43.48% remaining) despite 567× fewer passes — a simple
token model forces label-list/document token ratio ≈156.9, so either
documents are tiny or counting excludes repeats. Threshold calibration on 20
documents lifts F1 .144 → .232 (+61.11% relative; precision and recall each
≥ .1312, at least one ≤ .232), but at 1% prevalence 81.8% of labels have no
positive in the calibration set, forcing a global threshold the abstract
never states. "Matches / as well as or better" across 7 label sets comes
with numbers for only one set and no equivalence margin. Pure standard
library, exact `Fraction` arithmetic, 12 tests, 6 benchmark tables.
