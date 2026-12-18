"""Cấu hình tập trung cho toàn bộ thực nghiệm.

Mọi hằng số dùng chung (seed, kích thước mạch, lưới tuning, đường dẫn) nằm ở đây
để các module còn lại không hard-code. Thay đổi một giá trị ở đây sẽ lan ra
toàn bộ pipeline.
"""

from pathlib import Path

# ----------------------------------------------------------------- đường dẫn
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "sonar.csv"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "paper" / "figures"

# Package có thể chạy ở hai nơi: trong project gốc (kết quả ở ROOT/results)
# hoặc trong thư mục nộp (kết quả được đặt sẵn ở 03_So_lieu). Chọn thư mục nào
# tồn tại để make_figures không phụ thuộc vị trí.
_DATA_DIRS = [RESULTS_DIR, ROOT / "03_So_lieu"]
for _d in _DATA_DIRS:
    if _d.is_dir() and any(_d.glob("*.csv")):
        RESULTS_READ_DIR = _d
        break
else:
    RESULTS_READ_DIR = RESULTS_DIR

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------- dữ liệu
N_QUBITS = 6
TARGET_NAMES = {"M": 1, "R": -1}   # M = mine (+1), R = rock (-1)
TEST_SIZE = 0.30
RANDOM_STATE = 42

# ----------------------------------------------------------------- mạch lượng tử
N_CNOT = 2 * (N_QUBITS - 1)        # 5 khối CNOT-RZ-CNOT => 10 CNOT
PCA_VARIANCE_EXPECTED = 63.15      # % kiểm tra ở test_preprocessing

# ----------------------------------------------------------------- lưới tuning
# Ba họ kernel cần lưới riêng. Quantum có (C, alpha) vì alpha là bandwidth của nó,
# tương ứng với gamma của RBF — nếu chỉ tune C thì ngân sách không đối xứng.
C_GRID_FIXED = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]   # khảo sát C cho QSVM
RBF_C_GRID = [0.5, 1, 2, 5, 10, 50]
RBF_GAMMA_GRID = ["scale", 0.01, 0.03, 0.1, 0.3, 1.0, 2.0, 3.0]
POLY_DEGREE_GRID = [2, 3]
POLY_C_GRID = [0.5, 1, 2, 5, 10]
POLY_GAMMA_GRID = ["scale", 0.1]
LINEAR_C_GRID = [0.1, 0.5, 1, 2, 5, 10, 50]
QUANTUM_C_GRID = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
ALPHA_MULTIPLIERS = [0.25, 0.4, 0.5, 0.75, 1.0, 1.25]   # hệ số nhân của pi

# Lưới riêng cho 60 đặc trưng (baseline full-dimensional). Không dùng lại lưới
# 6-D ở trên: trên 60 chiều đã chuẩn hoá, ||x-z||^2 trung bình khoảng 2*d = 120,
# nên gamma phải cỡ 1/(d*var) ~ 0.017. Các giá trị 1.0-3.0 của lưới 6-D sẽ cho
# exp(-gamma*120) ~ 0, tức kernel ~ ma trận đơn vị, và RBF sụp đổ một cách giả tạo.
# 8 giá trị = cùng số điểm lưới với không gian 6-D (6 C x 8 gamma = 48).
# Bỏ 0.1 vì trên 60-D đã chuẩn hoá, gamma = 0.1 cho exp(-0.1*120) ~ 6e-6, tức
# kernel xấp xỉ ma trận đơn vị; giữ lại chỉ tạo một điểm lưới suy biến.
RBF_GAMMA_GRID_60D = ["scale", 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 6e-2, 0.12]
POLY_GAMMA_GRID_60D = ["scale", 1e-3, 1e-2, 0.1]

# ----------------------------------------------------------------- CV
N_SPLITS = 5
N_REPEATS = 10          # cho repeated CV
INNER_SPLITS = 5        # cho nested CV
INNER_SEED = 7
N_BOOTSTRAP = 5000
N_PERMUTATIONS = 5000
LAMBDA_GRID = [1e-4, 1e-3, 1e-2, 1e-1]

# ----------------------------------------------------------------- BTQK
N_BLOCKS = 6
QUBITS_PER_BLOCK = 10

# ----------------------------------------------------------------- in ấn
SEP = "=" * 78
