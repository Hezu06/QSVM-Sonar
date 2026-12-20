# QSVM-Sonar — Phân tích và đánh giá Quantum Kernel SVM trên tín hiệu Sonar dưới nước

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PennyLane](https://img.shields.io/badge/PennyLane-0.45%2B-purple.svg)](https://pennylane.ai/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.4%2B-orange.svg)](https://scikit-learn.org/)
[![Repo](https://img.shields.io/badge/GitHub-Hezu06%2FQSVM--Sonar-181717.svg)](https://github.com/Hezu06/QSVM-Sonar)

Repository này chứa mã nguồn thí nghiệm và số liệu nguồn (CSV) cho đồ án môn học **INT3131**:

> **Phân tích và đánh giá Quantum Kernel SVM trong bài toán phân loại tín hiệu Sonar dưới nước**

**Sinh viên:** Nguyễn Trung Hiếu — MSV 24020128 — Lớp 2627I_INT3131_2  
**Giảng viên hướng dẫn:** TS. Nghiêm Nguyễn Việt Dũng  
**Đơn vị:** Khoa Công nghệ Thông tin, Trường Đại học Công nghệ — ĐHQGHN (VNU-UET)  
**Phiên bản số liệu:** commit `2e2a114` — https://github.com/Hezu06/QSVM-Sonar/commit/2e2a114

---

## 1. Câu hỏi và kết luận ngắn

Câu hỏi: một quantum kernel 6 qubit có vượt các kernel cổ điển trên Sonar khi cùng tiền xử lý, cùng ngân sách tune và cùng giao thức đánh giá?

Kết luận hiện tại: **không có bằng chứng vượt trội**; kết quả còn phụ thuộc mạnh vào chế độ đánh giá:

| Chế độ | Quantum | Matched RBF | Kết luận |
|---|---:|---:|---|
| Random CV P2 (10 partition) | **76.69 ± 2.79%** | **78.90 ± 1.28%** | Δ −2.21, A p=0.565, block CI [−5.85,+1.03] → không phân biệt được |
| Blocked K=5 (5 offset) | **57.66 ± 1.06%** | **53.18 ± 4.55%** | Δ +4.48, A p=0.541, block CI chứa 0 → chưa phân biệt được |
| Blocked K=5, Linear | 57.66% | Linear **72.58%** | Q−Linear −14.92, A p=0.0078, block CI dưới 0 |

- **MDE 80%** của A cho Quantum−matched trong random CV là **10.89 pp**; blocked K=5 là **21.08 pp** → “không phân biệt được” không đồng nghĩa “tương đương”.
- **Positive control:** oracle 100% cho 14 target v2 + 12 target high-g, nhưng theo tiêu chí A-only (cả nhánh quantum và null arm) **không cặp nào đạt**. Chỉ nhánh null top-3 Fixed có A p=0.021; nhánh quantum p=0.451.
- **Blocked 20 cấu hình** (chỉ mô tả): Q 60.77, matched 57.47, Linear 74.18; 1-NN 6-PC giảm 78.83→56.61, majority 53.1. Random CV là nội suy lạc quan vì nhạy với cấu trúc thứ tự thu thập.
- **Hình học:** tại γ=1.30, Quantum raw CKA 0.1572 vs RBF 0.1321; excess 0.1166 vs 0.0875; HSIC 0.0184 vs 0.0128; excess/HSIC nằm trong envelope 209 γ. Không thể kết luận “chỉ là bandwidth” hay “Quantum luôn khớp nhãn tốt hơn”.
- **60-D/BTQK:** block matched RBF 81.24 vs BTQK 79.03, A p=0.430; χ² 60-D (không L1) 80.83, Laplacian 84.48.
- **Lưới C chung** (Quantum và matched RBF cùng lưới {0.1, 0.5, 1, 2, 5, 10, 50}): Quantum 75.72 ± 2.32% so với matched 78.90 ± 1.28%, Δ −3.17 pp, p=0.373 → không đổi kết luận.
- **Chọn siêu tham số theo khối** (blocked K=5): RBF tuned và Polynomial phục hồi lên 67–72% (inner CV ngẫu nhiên là một phần nguyên nhân mức sụp), nhưng Linear vẫn vượt Quantum ở cả 5 offset và cả 3 biến thể R/A1/A2 (−14.92 / −12.58 / −17.54 pp).
- **Quét số chiều** (d = 6, 10, 15 PC và 60-D, refit-trong-fold): Quantum phẳng (76.69 / 76.34 / 75.66); Laplacian 60-D đạt 84.48% dưới random CV (+8.55 pp so với 6-PC, p thô 0.035) nhưng lợi thế biến mất dưới blocked K=5 (64.17 so với 60.80) → lợi thế 60-D là nội suy; nén 6-PC không phải nút thắt của quantum kernel.

---

## 2. Cấu trúc repository

```text
QSVM-Sonar/
├── README.md
├── requirements.txt
├── sonar.csv                  # 208 mẫu Sonar (60 đặc trưng)
├── sonar_qsvm/                # Mã nguồn thí nghiệm
│   ├── config.py              # Seed, lưới tuning, đường dẫn
│   ├── data.py                # Chia stratified 145/63 (seed 42)
│   ├── preprocessing.py       # StandardScaler → PCA(6) → MinMax[0, π]
│   ├── quantum_kernel.py      # Feature map 6 qubit, Gram, state-vector cache
│   ├── models.py              # QSVM và các baseline kernel
│   ├── clean_protocol.py      # P2 clean nested 10 partition, flat, H6/H11
│   ├── bandwidth_fold_sensitivity.py  # chọn γ trong outer-train fold + sensitivity γ
│   ├── positive_control_v2.py # Positive control v2 (14 target)
│   ├── positive_control_highg.py
│   ├── positive_control_master.py
│   ├── blocked_repeated.py    # Blocked CV 20 cấu hình + 208 source check
│   ├── blocked_k5_inference.py# Blocked K=5, A/B/C
│   ├── uncertainty_abc.py     # A (corrected t), B (pooled bootstrap), C (block)
│   ├── mde_summary.py         # MDE 80% từ SE
│   ├── cka_gamma_labels.py    # CKA(γ), excess, HSIC
│   ├── common_c_grid.py       # lưới C chung Quantum vs matched RBF
│   ├── blocked_inner_cv.py    # chọn siêu tham số theo khối trong blocked K=5
│   ├── pca_dim_sweep.py       # quét số chiều 6/10/15/60-D dưới random CV
│   ├── blocked_dim_sweep.py   # quét số chiều dưới blocked K=5
│   ├── p2_6pc_ablation.py, p2_60d_btqk.py, ...
└── results/                   # CSV nguồn cho mọi số trong báo cáo/slide
```

Các thư mục/file không đưa lên repo: báo cáo/slide bản nộp, `_work/`, PDF sách, paper nháp, archive, model checkpoint.

---

## 3. Giao thức chính

- **Protocol A:** stratified 145 train / 63 holdout, seed 42; mọi biến đổi chỉ fit trên train.
- **P1/P2:** P1 fit `StandardScaler → PCA(6) → MinMax[0, π]` một lần trên outer-train; **P2 refit trong từng inner fold** và là kết quả chính.
- **Random CV:** outer 5-fold × 10 partition (seed 42–51), inner 5-fold (seed 7), 145 mẫu train; dùng để đo nội suy trong phân bố góc.
- **Blocked CV:** trong từng lớp, sắp theo thứ tự dòng, xoay offset 0–4, cắt K khối liền nhau; K=5 là bảng công bằng cùng số fold với random; 20 cấu hình K∈{4,5,6,8} là stress test mô tả. Không có object ID nên blocked chỉ là proxy, không phải grouped CV thật.
- **A/B/C:** A = corrected resampled t (Nadeau–Bengio/Bouckaert–Frank; 50 hiệu fold, df=49, hoặc 25 hiệu fold/df=24 cho blocked K=5) là kiểm định chính; B = pooled OOF bootstrap 145 mẫu; C = within-class block bootstrap theo thứ tự dòng. B/C chỉ hỗ trợ; báo cáo dùng A và C (block bootstrap), B vẫn có trong CSV để đối chiếu.
- **Không dùng** các cụm “pre-registered”; các phân tích positive control/blocked K=5 được định nghĩa sau giai đoạn thăm dò.

---

## 4. Tái lập

```bash
pip install -r requirements.txt

python -m sonar_qsvm.clean_protocol
python -m sonar_qsvm.bandwidth_fold_sensitivity
python -m sonar_qsvm.blocked_repeated
python -m sonar_qsvm.blocked_k5_inference
python -m sonar_qsvm.positive_control_v2
python -m sonar_qsvm.positive_control_highg
python -m sonar_qsvm.positive_control_highg_infer
python -m sonar_qsvm.positive_control_master
python -m sonar_qsvm.uncertainty_abc
python -m sonar_qsvm.mde_summary
python -m sonar_qsvm.cka_gamma_labels
python -m sonar_qsvm.p2_6pc_ablation
python -m sonar_qsvm.p2_60d_btqk
python -m sonar_qsvm.common_c_grid
python -m sonar_qsvm.blocked_inner_cv
python -m sonar_qsvm.pca_dim_sweep
python -m sonar_qsvm.blocked_dim_sweep
```

Một số module nặng (positive control/high-g, blocked lặp) chạy vài phút đến vài chục phút trên CPU; không cần GPU. Toàn bộ là mô phỏng state-vector lý tưởng (PennyLane `default.qubit`), không phải hardware lượng tử.

---

## 5. Ghi chú về số liệu

- Các con số headline trong báo cáo/slide được sinh trực tiếp hoặc đối chiếu với `results/*.csv`.
- `results/positive_control_v2_predictions.csv` và `results/positive_control_highg_selected_predictions.csv` là prediction gốc để tính A/B/C.
- Không có kết luận nào dùng “nhỉnh/nghiêng/dẫn đầu” cho so sánh có A p>0.05 hoặc CI chứa 0.
- Đây là case study có đối chứng ở quy mô nhỏ, không phải tuyên bố về QML nói chung.
