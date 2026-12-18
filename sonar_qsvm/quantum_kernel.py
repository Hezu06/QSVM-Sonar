"""Mạch lượng tử, state-vector caching và tính ma trận kernel.

Hai điểm cần lưu ý về mặt phương pháp:

1. Mạch ở đây KHÔNG có tham số huấn luyện. Nó là một feature map cố định
   U(x), nên kernel là một hàm giải tích của dữ liệu. Vì vậy nghiên cứu này
   kiểm định inductive bias của kernel đó, không kiểm định tài nguyên tính toán
   lượng tử.

2. State-vector caching là tối ưu mô phỏng cổ điển (tính mỗi trạng thái một lần
   rồi nhân ma trận). Nó không chuyển được lên hardware vì định lý no-cloning.
"""

import numpy as np
import pennylane as qml

from . import config

_DEVICE = qml.device("default.qubit", wires=config.N_QUBITS)


@qml.qnode(_DEVICE)
def feature_map(x):
    """U(x)|0^n>: angle encoding + 5 khối CNOT-RZ-CNOT láng giềng."""
    for i in range(config.N_QUBITS):
        qml.RY(x[i], wires=i)
    for i in range(config.N_QUBITS - 1):
        qml.CNOT(wires=[i, i + 1])
        qml.RZ(x[i] * x[i + 1], wires=i + 1)
        qml.CNOT(wires=[i, i + 1])
    return qml.state()


@qml.qnode(_DEVICE)
def feature_map_ry_only(x):
    """Ablation: chỉ angle encoding, không vướng víu."""
    for i in range(config.N_QUBITS):
        qml.RY(x[i], wires=i)
    return qml.state()


@qml.qnode(_DEVICE)
def feature_map_ent_only(x):
    """Ablation: chỉ tầng vướng víu, khởi tạo H^n."""
    for i in range(config.N_QUBITS):
        qml.Hadamard(wires=i)
    for i in range(config.N_QUBITS - 1):
        qml.CNOT(wires=[i, i + 1])
        qml.RZ(x[i] * x[i + 1], wires=i + 1)
        qml.CNOT(wires=[i, i + 1])
    return qml.state()


@qml.qnode(_DEVICE)
def feature_map_full_zz(x):
    """Biến thể: đủ 15 cặp qubit thay vì 5 cặp láng giềng."""
    for i in range(config.N_QUBITS):
        qml.RY(x[i], wires=i)
    for i in range(config.N_QUBITS):
        for j in range(i + 1, config.N_QUBITS):
            qml.CNOT(wires=[i, j])
            qml.RZ(x[i] * x[j], wires=j)
            qml.CNOT(wires=[i, j])
    return qml.state()


@qml.qnode(_DEVICE)
def feature_map_ring2(x):
    """Biến thể: vòng (kể cả cặp 5-0), 2 vòng lặp."""
    for i in range(config.N_QUBITS):
        qml.RY(x[i], wires=i)
    for _ in range(2):
        for i in range(config.N_QUBITS):
            j = (i + 1) % config.N_QUBITS
            qml.CNOT(wires=[i, j])
            qml.RZ(x[i] * x[j], wires=j)
            qml.CNOT(wires=[i, j])
    return qml.state()


def amplitude_kernel(ref, qry, centre=False, clip=False):
    """Kernel của amplitude encoding: bình phương cosine giữa vector chuẩn hoá.

    Nạp 60 đặc trưng vào 2^6 = 64 biên độ; kernel fidelity trở thành
    |<a|b>|^2 = cos^2, tức một kernel cổ điển thuần tuý (đa thức thuần nhất
    bậc 2). Hàm này không cần mô phỏng mạch — đó chính là điểm cần nói.

    Thứ tự tham số giống ``gram``: ``ref`` là tập tham chiếu (train), ``qry`` là
    tập cần tính (test); trả về ma trận (len(qry), len(ref)) đúng như
    ``kernel='precomputed'`` yêu cầu.

    ``centre`` căn theo trung bình của ``ref`` rồi áp cùng phép dịch cho ``qry``
    — không căn riêng từng tập, vì làm vậy là rò rỉ thông tin test.
    """
    ref = np.asarray(ref, float)
    qry = np.asarray(qry, float)
    if centre:
        mu = ref.mean(axis=0, keepdims=True)
        ref, qry = ref - mu, qry - mu
    if clip:
        ref, qry = np.clip(ref, 0, None), np.clip(qry, 0, None)
    ref = ref / np.maximum(np.linalg.norm(ref, axis=1, keepdims=True), 1e-12)
    qry = qry / np.maximum(np.linalg.norm(qry, axis=1, keepdims=True), 1e-12)
    return (qry @ ref.T) ** 2


def states(X: np.ndarray, circuit=feature_map) -> np.ndarray:
    """Tính state vector cho từng mẫu (N, 2^n)."""
    return np.array([circuit(x) for x in X])


def gram(A: np.ndarray, B: np.ndarray = None) -> np.ndarray:
    """Ma trận fidelity |<phi_a|phi_b>|^2.

    Nếu B=None thì tính Gram vuông của A; nếu có B thì trả về cross-kernel
    (len(B), len(A)) — đúng thứ tự sklearn yêu cầu cho kernel='precomputed'.
    """
    B = A if B is None else B
    return np.abs(B @ A.conj().T) ** 2


def kernel_from_arrays(X_train_q, X_test_q=None, circuit=feature_map):
    """Tiện ích: từ mảng góc -> (K_train, K_test)."""
    S_tr = states(X_train_q, circuit)
    K_tr = gram(S_tr)
    if X_test_q is None:
        return K_tr, None
    S_te = states(X_test_q, circuit)
    return K_tr, gram(S_tr, S_te)


def kernel_diagnostics(K: np.ndarray, y: np.ndarray = None) -> dict:
    """Đặc trưng phổ của Gram matrix — dùng để giải thích hành vi kernel."""
    n = len(K)
    ev = np.clip(np.linalg.eigvalsh(K)[::-1], 0, None)
    off = K[~np.eye(n, dtype=bool)]
    out = {
        "trace": round(float(np.trace(K)), 2),
        "rank": int(np.linalg.matrix_rank(K)),
        # participation ratio: định nghĩa "effective rank" dùng trong báo cáo
        "effective_rank": round(float(ev.sum() ** 2 / np.sum(ev ** 2)), 2),
        "lambda_max": float(ev[0]),
        "lambda_min": float(max(ev[-1], 0)),
        "condition_number": float(ev[0] / max(ev[-1], 1e-18)),
        "offdiag_mean": round(float(off.mean()), 4),
        "offdiag_median": round(float(np.median(off)), 4),
        "frac_offdiag_below_0.01": round(float(np.mean(off < 0.01)), 4),
        "frac_offdiag_below_0.05": round(float(np.mean(off < 0.05)), 4),
    }
    if y is not None:
        same = (y[:, None] == y[None, :]) & ~np.eye(n, dtype=bool)
        diff = (y[:, None] != y[None, :])
        out["within_class_mean"] = round(float(K[same].mean()), 4)
        out["between_class_mean"] = round(float(K[diff].mean()), 4)
        # Kernel tham chiếu identity có trung bình between-class = 0, nên phép
        # chia dưới đây không xác định. Trả NaN thay vì inf để không lọt vào
        # bảng số liệu, và không phát RuntimeWarning.
        between = float(K[diff].mean())
        out["within_between_ratio"] = (
            round(float(K[same].mean()) / between, 2) if between > 1e-12
            else float("nan"))
    return out


def block_kernel(X_train_q, X_test_q, n_blocks=config.N_BLOCKS,
                 qubits_per_block=config.QUBITS_PER_BLOCK):
    """BTQK: chia 60 đặc trưng thành 6 khối 10 chiều, cộng trung bình kernel.

    Đây là mô hình cộng tuyến tính của 6 feature map độc lập; nó không mô hình
    hoá tương tác giữa các đặc trưng thuộc hai khối khác nhau.
    """
    dev = qml.device("default.qubit", wires=qubits_per_block)

    @qml.qnode(dev)
    def block_circuit(x):
        for i in range(qubits_per_block):
            qml.RY(x[i], wires=i)
        for i in range(qubits_per_block - 1):
            qml.CNOT(wires=[i, i + 1])
            qml.RZ(x[i] * x[i + 1], wires=i + 1)
            qml.CNOT(wires=[i, i + 1])
        return qml.state()

    K_tr = np.zeros((len(X_train_q), len(X_train_q)))
    K_te = np.zeros((len(X_test_q), len(X_train_q)))
    for b in range(n_blocks):
        sl = slice(b * qubits_per_block, (b + 1) * qubits_per_block)
        S_tr = np.array([block_circuit(z[sl]) for z in X_train_q])
        S_te = np.array([block_circuit(z[sl]) for z in X_test_q])
        K_tr += np.abs(S_tr @ S_tr.conj().T) ** 2
        K_te += np.abs(S_te @ S_tr.conj().T) ** 2
    return K_tr / n_blocks, K_te / n_blocks
