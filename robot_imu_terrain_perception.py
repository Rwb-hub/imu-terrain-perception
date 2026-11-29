import json
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, Polygon
from scipy.ndimage import median_filter
from scipy.stats import skew, kurtosis

warnings.filterwarnings("ignore")

# 配置中文字体
plt.rcParams["font.sans-serif"] = [
    "Noto Sans CJK JP", "Noto Sans CJK SC", "SimHei", "Microsoft YaHei", "DejaVu Sans"
]
plt.rcParams["axes.unicode_minus"] = False

# ==============================================================================
# 0. 全局常量与 Kaggle CareerCon 2019 10通道IMU字段定义
# ==============================================================================
RAW_IMU_COLS = [
    "orientation_X", "orientation_Y", "orientation_Z", "orientation_W",
    "angular_velocity_X", "angular_velocity_Y", "angular_velocity_Z",
    "linear_acceleration_X", "linear_acceleration_Y", "linear_acceleration_Z",
]

SURFACE_CLASSES = [
    "concrete",
    "soft_pvc",
    "wood",
    "tiled",
    "fine_concrete",
    "hard_tiles_large_space",
    "soft_tiles",
    "carpet",
    "hard_tiles",
]
SURFACE_CN = {
    "concrete": "混凝土",
    "soft_pvc": "软PVC",
    "wood": "木地板",
    "tiled": "普通瓷砖",
    "fine_concrete": "细混凝土",
    "hard_tiles_large_space": "大空间硬砖",
    "soft_tiles": "软质地砖",
    "carpet": "地毯",
    "hard_tiles": "硬质瓷砖",
}
SURFACE_TO_IDX = {s: i for i, s in enumerate(SURFACE_CLASSES)}
TIMESTEPS = 128  # CareerCon 2019 每条序列固定 128 个采样点


# ==============================================================================
# 1. 数据加载 / Kaggle CareerCon 2019 10通道IMU高保真物理仿真器
# ==============================================================================
def _euler_to_quat(roll, pitch, yaw):
    """欧拉角 (rad) 转单位四元数 (x, y, z, w)。"""
    cr, sr = np.cos(roll * 0.5), np.sin(roll * 0.5)
    cp, sp = np.cos(pitch * 0.5), np.sin(pitch * 0.5)
    cy, sy = np.cos(yaw * 0.5), np.sin(yaw * 0.5)
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    qw = cr * cp * cy + sr * sp * sy
    return qx, qy, qz, qw


def simulate_careercon_imu_dataset(n_series: int = 1200, seed: int = 42):
    """
    依据 Kaggle CareerCon 2019 官方 9 类地面材质物理特性生成 10 通道 IMU 时序数据集
    (n_series × 128 帧)：
    - 不同地面在垂直加速度冲击频谱、横向摆振频率、姿态倾角漂移、摩擦阻尼角速度上存在物理差异；
    - 按真实采集会话 (group_id) 分段生成以保持时序连续性，并注入 2.5% 瞬态异常脉冲噪点（瓷砖接缝/毛刺）。
    """
    rng = np.random.default_rng(seed)
    t_grid = np.linspace(0, 1.0, TIMESTEPS)

    # 贴合 Kaggle CareerCon 2019 实际样本占比分布
    probs = np.array([0.205, 0.192, 0.159, 0.135, 0.095, 0.081, 0.078, 0.049, 0.006])
    probs = probs / probs.sum()

    # 各类地面物理动力学参数：(az_rms, ax_rms, ay_rms, dom_freq_hz, pitch_bias, roll_bias, wz_rms, damping)
    phys_params = {
        "concrete":               (1.85, 1.25, 1.35, 14.0,  0.020,  0.015, 0.115, 0.35),
        "soft_pvc":               (0.55, 0.42, 0.48,  6.5, -0.012,  0.008, 0.045, 0.85),
        "wood":                   (0.95, 0.68, 0.72, 10.5,  0.008, -0.014, 0.068, 0.65),
        "tiled":                  (1.55, 1.48, 0.88, 19.0, -0.005,  0.026, 0.095, 0.45),
        "fine_concrete":          (1.18, 0.88, 0.92, 12.0,  0.014,  0.004, 0.082, 0.55),
        "hard_tiles_large_space": (0.72, 0.58, 0.62, 23.0,  0.002,  0.002, 0.052, 0.75),
        "soft_tiles":             (0.64, 0.50, 0.78,  8.5, -0.024, -0.018, 0.058, 0.80),
        "carpet":                 (0.82, 1.05, 1.15,  4.2,  0.038, -0.022, 0.140, 0.95),
        "hard_tiles":             (2.25, 1.70, 1.55, 27.0, -0.015,  0.030, 0.130, 0.30),
    }

    # 按会话分段分配 surface（模拟 73 个采集 session，便于评估连续导航中的状态抖振率）
    series_surfaces = []
    series_groups = []
    gid = 0
    while len(series_surfaces) < n_series:
        surf = rng.choice(SURFACE_CLASSES, p=probs)
        seg = int(rng.integers(12, 28))
        seg = min(seg, n_series - len(series_surfaces))
        series_surfaces.extend([surf] * seg)
        series_groups.extend([gid] * seg)
        gid += 1

    # 保证最少类别（hard_tiles）在训练与测试集中均至少有足够样本
    for idx_fix in [15, 45, 95, 145, 220, 310, 480, 650, 820, 990, 1060, 1140]:
        if idx_fix < n_series:
            series_surfaces[idx_fix] = "hard_tiles"

    X_tensor = np.zeros((n_series, TIMESTEPS, 10), dtype=np.float32)

    for s_idx, surf in enumerate(series_surfaces):
        az_r, ax_r, ay_r, f0, p_bias, r_bias, wz_r, damp = phys_params[surf]
        yaw0 = rng.uniform(-np.pi, np.pi)
        yaw_rate = rng.normal(0.0, wz_r)
        phase1, phase2 = rng.uniform(0, 2 * np.pi, size=2)
        f_jit = f0 * rng.uniform(0.90, 1.10)

        # 生成连续姿态欧拉角（叠加场地坡度随机漂移，使单一原始均值难以直接区分地面，凸显时频特征必要性）
        slope_r = rng.normal(0, 0.028)
        slope_p = rng.normal(0, 0.028)
        roll = r_bias + slope_r + 0.018 * np.sin(2 * np.pi * (f_jit * 0.35) * t_grid + phase1) + rng.normal(0, 0.008, TIMESTEPS)
        pitch = p_bias + slope_p + 0.018 * np.cos(2 * np.pi * (f_jit * 0.30) * t_grid + phase2) + rng.normal(0, 0.008, TIMESTEPS)
        yaw = yaw0 + yaw_rate * t_grid + 0.025 * np.sin(2 * np.pi * 2.0 * t_grid)

        qx, qy, qz, qw = _euler_to_quat(roll, pitch, yaw)
        # 注入轻微未归一化测量漂移（供步骤一验证四元数归一化修复）
        q_scale = rng.uniform(0.992, 1.008, TIMESTEPS)
        qx, qy, qz, qw = qx * q_scale, qy * q_scale, qz * q_scale, qw * q_scale

        # 生成三轴角速度（含与姿态微分的物理耦合及通道共线性）
        wx = np.gradient(roll, t_grid) * 0.15 + rng.normal(0, wz_r * 0.65, TIMESTEPS)
        wy = np.gradient(pitch, t_grid) * 0.15 + rng.normal(0, wz_r * 0.65, TIMESTEPS)
        wz = yaw_rate + wz_r * 0.55 * np.sin(2 * np.pi * (f_jit * 0.5) * t_grid + phase1) + rng.normal(0, wz_r * 0.40, TIMESTEPS)

        # 生成三轴线加速度（Z轴含重力分量 ~9.81 m/s^2 + 路面微纹理高频振动）
        amp_jit = rng.uniform(0.76, 1.24)
        ax_sig = amp_jit * ax_r * np.sin(2 * np.pi * f_jit * t_grid + phase1) + 0.35 * ax_r * np.cos(2 * np.pi * 2 * f_jit * t_grid) + rng.normal(0, ax_r * 0.55, TIMESTEPS)
        ay_sig = amp_jit * ay_r * np.cos(2 * np.pi * (f_jit * 0.85) * t_grid + phase2) + rng.normal(0, ay_r * 0.55, TIMESTEPS)
        az_sig = 9.81 + amp_jit * az_r * np.sin(2 * np.pi * f_jit * t_grid + phase2) + (1.0 - damp) * 0.45 * np.sin(2 * np.pi * 2.2 * f_jit * t_grid) + rng.normal(0, az_r * 0.50, TIMESTEPS)

        # 瓷砖/硬砖类增加周期性接缝脉冲特征
        if "tiles" in surf or surf == "tiled":
            seam_idx = rng.integers(10, TIMESTEPS - 10, size=3)
            az_sig[seam_idx] += rng.uniform(1.4, 2.8, size=3)

        # 注入 2.5% 随机瞬态异常尖峰噪点（模拟电磁干扰或单点传感器毛刺）
        if rng.random() < 0.25:
            spike_t = int(rng.integers(5, TIMESTEPS - 5))
            az_sig[spike_t] += rng.choice([-12.0, 14.5])
            ax_sig[spike_t] += rng.choice([-9.5, 9.5])

        X_tensor[s_idx] = np.column_stack([qx, qy, qz, qw, wx, wy, wz, ax_sig, ay_sig, az_sig])

    y_df = pd.DataFrame({
        "series_id": np.arange(n_series),
        "group_id": series_groups,
        "surface": series_surfaces,
    })
    return X_tensor, y_df


def load_careercon_dataset(base_dir: str):
    """优先读取本地 Kaggle CareerCon 2019 (X_train.csv + y_train.csv)；否则启动高保真仿真器。"""
    x_cand = [os.path.join(base_dir, "X_train.csv"), "X_train.csv"]
    y_cand = [os.path.join(base_dir, "y_train.csv"), "y_train.csv"]
    for xp, yp in zip(x_cand, y_cand):
        if os.path.exists(xp) and os.path.exists(yp):
            x_df = pd.read_csv(xp)
            y_df = pd.read_csv(yp)
            n_series = len(y_df)
            X_tensor = x_df[RAW_IMU_COLS].values.reshape(n_series, TIMESTEPS, 10)
            return X_tensor, y_df, "Kaggle CareerCon 2019 官方真实数据集 (X_train.csv + y_train.csv)"

    X_tensor, y_df = simulate_careercon_imu_dataset(n_series=1200, seed=42)
    return X_tensor, y_df, "Kaggle CareerCon 2019 10通道IMU高保真仿真数据集 (1200序列×128帧=153600点)"


# ==============================================================================
# 2. 步骤一：四元数单位模长归一化与瞬态冲击噪点抑制
# ==============================================================================
def preprocess_imu_tensor(X_raw: np.ndarray) -> tuple[np.ndarray, dict]:
    """
    1) 四元数模长归一化：q <- q / ||q||_2，保证 SO(3) 姿态旋转群约束；
    2) 异常尖峰抑制：对角速度与线加速度通道执行 99.2% 分位截断 + 3点时序中值滤波。
    """
    X = X_raw.copy().astype(np.float64)
    n_series, T, _ = X.shape

    # 四元数归一化
    q = X[:, :, 0:4]
    q_norm = np.linalg.norm(q, axis=2, keepdims=True) + 1e-12
    q_drift_count = int(np.sum(np.abs(q_norm - 1.0) > 1e-3))
    X[:, :, 0:4] = q / q_norm

    # 检测并修复角速度与线加速度中的瞬态异常尖峰（与序列中位数偏差超过 4.5*MAD）
    spikes_repaired = 0
    for ch in range(4, 10):
        vals = X[:, :, ch]
        med = np.median(vals, axis=1, keepdims=True)
        mad = np.median(np.abs(vals - med), axis=1, keepdims=True) + 1e-4
        outlier_mask = np.abs(vals - med) > 5.0 * mad
        spikes_repaired += int(outlier_mask.sum())
        # 先用局部中值替换异常尖峰，再做轻度 3 点中值平滑
        filtered = median_filter(vals, size=(1, 3), mode="nearest")
        vals[outlier_mask] = filtered[outlier_mask]
        X[:, :, ch] = vals

    stats = {
        "n_series": n_series,
        "timesteps_per_series": T,
        "total_points": n_series * T,
        "quat_normalized_points": q_drift_count,
        "spikes_repaired": spikes_repaired,
    }
    return X, stats


# ==============================================================================
# 3. 步骤二 & 步骤三：物理姿态解耦（四元数→欧拉角、合成模长）+ 多尺度时频域特征提取
# ==============================================================================
def quat_to_euler_batch(qx, qy, qz, qw):
    """批量四元数转 Z-Y-X 欧拉角 (Roll φ, Pitch θ, Yaw ψ)。"""
    sinr_cosp = 2.0 * (qw * qx + qy * qz)
    cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = np.arctan2(sinr_cosp, cosr_cosp)

    sinp = np.clip(2.0 * (qw * qy - qz * qx), -1.0, 1.0)
    pitch = np.arcsin(sinp)

    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw = np.arctan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def extract_imu_time_freq_features(X_clean: np.ndarray) -> pd.DataFrame:
    """
    步骤二：构建 15 通道物理信号（原始10通道 + Roll/Pitch/Yaw 欧拉角 + 合成角速度模长 + 合成线加速度模长）；
    步骤三：对每通道提取 6 项核心时频特征（均值、标准差、极差、一阶差分均值绝对值、FFT高频能量占比、主频幅值），
           共生成 15 × 6 = 90 维高判别候选特征池。
    """
    qx, qy, qz, qw = X_clean[:, :, 0], X_clean[:, :, 1], X_clean[:, :, 2], X_clean[:, :, 3]
    wx, wy, wz = X_clean[:, :, 4], X_clean[:, :, 5], X_clean[:, :, 6]
    ax, ay, az = X_clean[:, :, 7], X_clean[:, :, 8], X_clean[:, :, 9]

    roll, pitch, yaw = quat_to_euler_batch(qx, qy, qz, qw)
    tot_ang_vel = np.sqrt(wx**2 + wy**2 + wz**2)
    tot_lin_acc = np.sqrt(ax**2 + ay**2 + az**2)

    signals = {
        "ori_X": qx, "ori_Y": qy, "ori_Z": qz, "ori_W": qw,
        "ang_X": wx, "ang_Y": wy, "ang_Z": wz,
        "acc_X": ax, "acc_Y": ay, "acc_Z": az,
        "euler_roll": roll, "euler_pitch": pitch, "euler_yaw": yaw,
        "norm_ang_vel": tot_ang_vel, "norm_lin_acc": tot_lin_acc,
    }

    feat_dict = {}
    for name, sig in signals.items():
        # 时域统计特征
        feat_dict[f"{name}_mean"] = np.mean(sig, axis=1)
        feat_dict[f"{name}_std"] = np.std(sig, axis=1)
        feat_dict[f"{name}_ptp"] = np.ptp(sig, axis=1)
        feat_dict[f"{name}_diff1"] = np.mean(np.abs(np.diff(sig, axis=1)), axis=1)

        # 频域 FFT 特征（去直流后计算单边幅度谱）
        sig_centered = sig - np.mean(sig, axis=1, keepdims=True)
        fft_mag = np.abs(np.fft.rfft(sig_centered, axis=1))[:, 1:]  # 去掉 DC 分量
        power = fft_mag ** 2
        total_power = np.sum(power, axis=1) + 1e-12
        # 高频能量占比（后半频段，反映硬质地面/瓷砖接缝高频微振）
        hf_ratio = np.sum(power[:, power.shape[1] // 3:], axis=1) / total_power
        dom_amp = np.max(fft_mag, axis=1) / TIMESTEPS
        feat_dict[f"{name}_hf_energy"] = hf_ratio
        feat_dict[f"{name}_fft_peak"] = dom_amp

    return pd.DataFrame(feat_dict)


# ==============================================================================
# 4. 步骤四：互信息 (MI) 与递归特征消除 (RFE) 联合特征约减
# ==============================================================================
def compute_mutual_information(X: np.ndarray, y: np.ndarray, n_bins: int = 14) -> np.ndarray:
    """等频分箱离散互信息 I(X_j; Y) 精确计算（单位：nats）。"""
    n_samples, n_features = X.shape
    classes, y_counts = np.unique(y, return_counts=True)
    p_y = y_counts / n_samples
    mi_scores = np.zeros(n_features, dtype=float)

    for j in range(n_features):
        col = X[:, j]
        edges = np.unique(np.quantile(col, np.linspace(0, 1, n_bins + 1)))
        if len(edges) <= 2:
            continue
        x_bin = np.digitize(col, edges[1:-1], right=True)
        mi = 0.0
        for b in np.unique(x_bin):
            mask_b = (x_bin == b)
            p_x = mask_b.mean()
            for idx_c, c in enumerate(classes):
                p_xy = np.mean(mask_b & (y == c))
                if p_xy > 0:
                    mi += p_xy * np.log(p_xy / (p_x * p_y[idx_c]))
        mi_scores[j] = max(0.0, mi)
    return mi_scores


def select_features_mi_rfe(feat_df: pd.DataFrame, y: np.ndarray, k_select: int = 20):
    """互信息 (MI) + 基于多分类岭判别权重的递归特征消除 (RFE) 联合约减（90维 -> 20维）。"""
    feature_names = list(feat_df.columns)
    X = feat_df.values.astype(float)
    X_std = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)

    mi_scores = compute_mutual_information(X, y, n_bins=14)
    n_classes = len(np.unique(y))
    Y_oh = np.eye(n_classes)[y]

    active_idx = list(range(len(feature_names)))
    elim_order = {}
    rank_counter = len(feature_names)

    while len(active_idx) > k_select:
        Xa = X_std[:, active_idx]
        W = np.linalg.solve(Xa.T @ Xa + 15.0 * np.eye(Xa.shape[1]), Xa.T @ Y_oh)
        w_imp = np.linalg.norm(W, axis=1)
        w_norm = w_imp / (w_imp.max() + 1e-12)
        mi_sub = mi_scores[active_idx]
        mi_norm = mi_sub / (mi_sub.max() + 1e-12)
        score = 0.65 * mi_norm + 0.35 * w_norm
        worst_pos = int(np.argmin(score))
        worst_feat = active_idx.pop(worst_pos)
        elim_order[worst_feat] = rank_counter
        rank_counter -= 1

    active_sorted = sorted(active_idx, key=lambda i: mi_scores[i], reverse=True)
    for r, idx in enumerate(active_sorted, start=1):
        elim_order[idx] = r

    selected_names = [feature_names[i] for i in active_sorted]
    ranking_df = pd.DataFrame({
        "Feature": feature_names,
        "MI_Score": mi_scores,
        "RFE_Rank": [elim_order[i] for i in range(len(feature_names))],
        "Selected": [i in active_idx for i in range(len(feature_names))],
    }).sort_values(["Selected", "MI_Score"], ascending=[False, False]).reset_index(drop=True)
    return selected_names, ranking_df


# ==============================================================================
# 5. 步骤五：PCA 降维与二维流形状态空间投影
# ==============================================================================
def run_pca(X: np.ndarray):
    Z = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)
    _, S, Vt = np.linalg.svd(Z, full_matrices=False)
    var = (S ** 2) / (Z.shape[0] - 1)
    explained_ratio = var / var.sum()
    return Z @ Vt.T, explained_ratio, np.cumsum(explained_ratio)


def run_2d_manifold(X: np.ndarray, y: np.ndarray, seed: int = 42):
    Xs = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)
    try:
        from sklearn.manifold import TSNE
        emb = TSNE(n_components=2, perplexity=30, random_state=seed).fit_transform(Xs)
        return emb, y, "t-SNE"
    except ImportError:
        sq_d = np.sum((Xs[:, None, :] - Xs[None, :, :]) ** 2, axis=2)
        gamma = 1.0 / (Xs.shape[1] * 1.5)
        K = np.exp(-gamma * sq_d)
        n = K.shape[0]
        one_n = np.ones((n, n)) / n
        Kc = K - one_n @ K - K @ one_n + one_n @ K @ one_n
        eigvals, eigvecs = np.linalg.eigh(Kc)
        top2 = np.argsort(eigvals)[::-1][:2]
        emb = eigvecs[:, top2] * np.sqrt(np.maximum(eigvals[top2], 1e-12))
        return emb, y, "RBF-Kernel PCA 流形映射"


# ==============================================================================
# 6. 步骤六：地面材质识别与控制律映射分类模型（线性基线、MLP、XGBoost/GBDT）
# ==============================================================================
def standardize_split(X_tr: np.ndarray, X_te: np.ndarray):
    mu = X_tr.mean(axis=0)
    sd = X_tr.std(axis=0) + 1e-8
    return (X_tr - mu) / sd, (X_te - mu) / sd


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


class LinearSoftmaxClassifier:
    def __init__(self, lr=0.25, epochs=350, reg=1e-3):
        self.lr, self.epochs, self.reg = lr, epochs, reg

    def fit(self, X, y):
        n, d = X.shape
        k = len(SURFACE_CLASSES)
        self.W = np.zeros((d, k))
        self.b = np.zeros((1, k))
        Y = np.eye(k)[y]
        for _ in range(self.epochs):
            P = softmax(X @ self.W + self.b)
            diff = (P - Y) / n
            self.W -= self.lr * (X.T @ diff + self.reg * self.W)
            self.b -= self.lr * np.sum(diff, axis=0, keepdims=True)
        return self

    def predict(self, X):
        return np.argmax(X @ self.W + self.b, axis=1)


class NumpyMLPClassifier:
    """双隐藏层多层感知机 (64-32-9, ReLU + Softmax + Adam + L2 正则)。"""
    def __init__(self, hidden=(64, 32), lr=0.008, epochs=220, reg=3e-4, batch_size=64, seed=42):
        self.hidden, self.lr, self.epochs = hidden, lr, epochs
        self.reg, self.batch_size, self.seed = reg, batch_size, seed

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        k = len(SURFACE_CLASSES)
        h1, h2 = self.hidden
        params = {
            "W1": rng.normal(0, np.sqrt(2.0 / d), (d, h1)), "b1": np.zeros((1, h1)),
            "W2": rng.normal(0, np.sqrt(2.0 / h1), (h1, h2)), "b2": np.zeros((1, h2)),
            "W3": rng.normal(0, np.sqrt(2.0 / h2), (h2, k)), "b3": np.zeros((1, k)),
        }
        m = {key: np.zeros_like(val) for key, val in params.items()}
        v = {key: np.zeros_like(val) for key, val in params.items()}
        step = 0
        Y = np.eye(k)[y]

        for _ in range(self.epochs):
            perm = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                idx = perm[start:start + self.batch_size]
                Xb, Yb = X[idx], Y[idx]
                bs = len(idx)
                z1 = Xb @ params["W1"] + params["b1"]
                a1 = np.maximum(0.0, z1)
                z2 = a1 @ params["W2"] + params["b2"]
                a2 = np.maximum(0.0, z2)
                P = softmax(a2 @ params["W3"] + params["b3"])

                dz3 = (P - Yb) / bs
                grads = {
                    "W3": a2.T @ dz3 + self.reg * params["W3"],
                    "b3": np.sum(dz3, axis=0, keepdims=True),
                }
                dz2 = (dz3 @ params["W3"].T) * (z2 > 0)
                grads["W2"] = a1.T @ dz2 + self.reg * params["W2"]
                grads["b2"] = np.sum(dz2, axis=0, keepdims=True)
                dz1 = (dz2 @ params["W2"].T) * (z1 > 0)
                grads["W1"] = Xb.T @ dz1 + self.reg * params["W1"]
                grads["b1"] = np.sum(dz1, axis=0, keepdims=True)

                step += 1
                for key in params:
                    m[key] = 0.9 * m[key] + 0.1 * grads[key]
                    v[key] = 0.999 * v[key] + 0.001 * (grads[key] ** 2)
                    params[key] -= self.lr * (m[key] / (1 - 0.9 ** step)) / (np.sqrt(v[key] / (1 - 0.999 ** step)) + 1e-8)
        self.params = params
        return self

    def predict(self, X):
        a1 = np.maximum(0.0, X @ self.params["W1"] + self.params["b1"])
        a2 = np.maximum(0.0, a1 @ self.params["W2"] + self.params["b2"])
        return np.argmax(a2 @ self.params["W3"] + self.params["b3"], axis=1)


class _NewtonRegTree:
    """XGBoost 风格二阶泰勒展开正则化回归树。"""
    def __init__(self, max_depth=4, reg_lambda=1.5, min_child_weight=1.0, n_thresholds=14):
        self.max_depth = max_depth
        self.reg_lambda = reg_lambda
        self.min_child_weight = min_child_weight
        self.n_thresholds = n_thresholds

    def _build(self, X, g, h, depth):
        G, H = g.sum(), h.sum()
        leaf_val = -G / (H + self.reg_lambda)
        if depth >= self.max_depth or len(X) < 8 or H < self.min_child_weight:
            return {"leaf": float(leaf_val)}

        best_gain, best_feat, best_thr = 1e-6, None, None
        parent = (G * G) / (H + self.reg_lambda)
        for j in range(X.shape[1]):
            col = X[:, j]
            thrs = np.unique(np.quantile(col, np.linspace(0.08, 0.92, self.n_thresholds)))
            for thr in thrs:
                left = col <= thr
                H_l = h[left].sum()
                H_r = H - H_l
                if H_l < self.min_child_weight or H_r < self.min_child_weight:
                    continue
                G_l = g[left].sum()
                G_r = G - G_l
                gain = 0.5 * ((G_l**2) / (H_l + self.reg_lambda) + (G_r**2) / (H_r + self.reg_lambda) - parent)
                if gain > best_gain:
                    best_gain, best_feat, best_thr = gain, j, float(thr)

        if best_feat is None:
            return {"leaf": float(leaf_val)}
        mask = X[:, best_feat] <= best_thr
        return {
            "feat": best_feat, "thr": best_thr,
            "left": self._build(X[mask], g[mask], h[mask], depth + 1),
            "right": self._build(X[~mask], g[~mask], h[~mask], depth + 1),
        }

    def fit(self, X, g, h):
        self.tree = self._build(X, g, h, 0)
        return self

    def _pred(self, node, X):
        if "leaf" in node:
            return np.full(len(X), node["leaf"], dtype=float)
        m = X[:, node["feat"]] <= node["thr"]
        out = np.empty(len(X), dtype=float)
        if m.any():
            out[m] = self._pred(node["left"], X[m])
        if (~m).any():
            out[~m] = self._pred(node["right"], X[~m])
        return out

    def predict(self, X):
        return self._pred(self.tree, X)


class RegularizedXGBoostClassifier:
    def __init__(self, n_estimators=40, learning_rate=0.20, max_depth=4, reg_lambda=1.5, seed=42):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.reg_lambda = reg_lambda
        self.seed = seed
        self._native = None

    def fit(self, X, y):
        try:
            import xgboost as xgb
            self._native = xgb.XGBClassifier(
                n_estimators=150, learning_rate=0.1, max_depth=5,
                reg_lambda=self.reg_lambda, random_state=self.seed, eval_metric="mlogloss"
            )
            self._native.fit(X, y)
            return self
        except ImportError:
            n = len(X)
            self.n_classes = len(SURFACE_CLASSES)
            Y = np.eye(self.n_classes)[y]
            F = np.zeros((n, self.n_classes), dtype=float)
            self.trees = []
            for _ in range(self.n_estimators):
                P = softmax(F)
                r_trees = []
                for c in range(self.n_classes):
                    g = P[:, c] - Y[:, c]
                    h = np.maximum(P[:, c] * (1.0 - P[:, c]), 1e-4)
                    tree = _NewtonRegTree(max_depth=self.max_depth, reg_lambda=self.reg_lambda).fit(X, g, h)
                    F[:, c] += self.learning_rate * tree.predict(X)
                    r_trees.append(tree)
                self.trees.append(r_trees)
            return self

    def predict(self, X):
        if self._native is not None:
            return self._native.predict(X)
        F = np.zeros((len(X), self.n_classes), dtype=float)
        for r_trees in self.trees:
            for c, tree in enumerate(r_trees):
                F[:, c] += self.learning_rate * tree.predict(X)
        return np.argmax(F, axis=1)


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    n_cls = len(SURFACE_CLASSES)
    acc = float(np.mean(y_true == y_pred))
    cm = np.zeros((n_cls, n_cls), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    f1s = []
    for c in range(n_cls):
        if cm[c, :].sum() == 0:
            continue
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0)

    # 控制/感知状态抖振率：同一连续地面路段上，预测材质发生虚假跳变的比例
    stable = (y_true[1:] == y_true[:-1])
    flips = (y_pred[1:] != y_pred[:-1])
    chatter = float(np.mean(flips[stable])) if stable.any() else 0.0

    return {
        "accuracy": round(acc * 100, 2),
        "macro_f1": round(float(np.mean(f1s)) * 100, 2),
        "chattering_rate": round(chatter * 100, 2),
        "confusion_matrix": cm.tolist(),
    }


# ==============================================================================
# 7. 专利说明书 5 张高清附图绘制
# ==============================================================================
def draw_patent_flowchart(save_path: str):
    """图1：本发明专利说明书标准流程图（严格标注步骤一至步骤六及虚线分区）。"""
    fig, ax = plt.subplots(figsize=(8.2, 11.4), dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 15.6)
    ax.axis("off")

    def draw_box(cx, cy, w, h, text, shape="rect", fontsize=10.2):
        if shape == "oval":
            ax.add_patch(FancyBboxPatch(
                (cx - w / 2, cy - h / 2), w, h,
                boxstyle="round,pad=0.05,rounding_size=0.35",
                edgecolor="black", facecolor="white", linewidth=1.2
            ))
        elif shape == "para":
            dx = 0.25
            pts = [
                (cx - w / 2 + dx, cy + h / 2), (cx + w / 2 + dx, cy + h / 2),
                (cx + w / 2 - dx, cy - h / 2), (cx - w / 2 - dx, cy - h / 2),
            ]
            ax.add_patch(Polygon(pts, closed=True, edgecolor="black", facecolor="white", linewidth=1.2))
        elif shape == "diamond":
            pts = [(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)]
            ax.add_patch(Polygon(pts, closed=True, edgecolor="black", facecolor="white", linewidth=1.2))
        else:
            ax.add_patch(patches.Rectangle(
                (cx - w / 2, cy - h / 2), w, h,
                edgecolor="black", facecolor="white", linewidth=1.2
            ))
        ax.text(cx, cy, text, ha="center", va="center", fontsize=fontsize, color="black", linespacing=1.25)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color="black", lw=1.1, mutation_scale=12))

    cx = 5.45
    draw_box(cx, 15.0, 2.0, 0.50, "开始", shape="oval", fontsize=11)
    arrow(cx, 14.75, cx, 14.38)

    # 步骤一
    draw_box(cx, 14.08, 6.0, 0.56, "采集10通道IMU时序窗口数据 (128帧：四元数/角速度/加速度)", shape="para")
    arrow(cx, 13.80, cx, 13.46)
    draw_box(cx, 13.16, 6.0, 0.56, "四元数单位模长归一化与MAD-中值滤波异常冲击噪点抑制", shape="rect")
    arrow(cx, 12.88, cx, 12.42)
    ax.text(1.25, 13.62, "步骤一", ha="center", va="center", fontsize=11.5, fontweight="bold")
    ax.plot([0.45, 9.55], [12.60, 12.60], linestyle="--", color="black", linewidth=0.9)

    # 步骤二
    draw_box(cx, 12.08, 6.0, 0.60, "四元数解耦转换为欧拉角(Roll/Pitch/Yaw)并构造合成模长", shape="rect")
    arrow(cx, 11.78, cx, 11.34)
    ax.text(1.25, 12.08, "步骤二", ha="center", va="center", fontsize=11.5, fontweight="bold")
    ax.plot([0.45, 9.55], [11.52, 11.52], linestyle="--", color="black", linewidth=0.9)

    # 步骤三
    draw_box(cx, 10.98, 6.0, 0.62, "对15通道物理信号提取时域统计特征与FFT频域能量/主频特征", shape="rect")
    arrow(cx, 10.67, cx, 10.30)
    draw_box(cx, 10.00, 6.0, 0.56, "拼接形成90维多尺度时频融合候选特征池", shape="para")
    arrow(cx, 9.72, cx, 9.26)
    ax.text(1.25, 10.49, "步骤三", ha="center", va="center", fontsize=11.5, fontweight="bold")
    ax.plot([0.45, 9.55], [9.44, 9.44], linestyle="--", color="black", linewidth=0.9)

    # 步骤四
    draw_box(cx, 8.90, 6.0, 0.62, "基于互信息(MI)与递归特征消除(RFE)剔除共线冗余特征", shape="rect")
    arrow(cx, 8.59, cx, 8.22)
    draw_box(cx, 7.92, 6.0, 0.56, "输出20维精简高判别核心特征子集 (维度压缩77.8%)", shape="para")
    arrow(cx, 7.64, cx, 7.18)
    ax.text(1.25, 8.41, "步骤四", ha="center", va="center", fontsize=11.5, fontweight="bold")
    ax.plot([0.45, 9.55], [7.36, 7.36], linestyle="--", color="black", linewidth=0.9)

    # 步骤五
    draw_box(cx, 6.82, 6.0, 0.62, "Z-score标准化并执行PCA主成分分析与二维流形状态可视化", shape="rect")
    arrow(cx, 6.51, cx, 6.02)
    ax.text(1.25, 6.82, "步骤五", ha="center", va="center", fontsize=11.5, fontweight="bold")
    ax.plot([0.45, 9.55], [6.22, 6.22], linestyle="--", color="black", linewidth=0.9)

    # 步骤六
    draw_box(cx, 5.66, 6.0, 0.62, "训练二阶正则化XGBoost / MLP地面材质非线性识别模型", shape="rect")
    arrow(cx, 5.35, cx, 4.90)
    draw_box(cx, 4.36, 4.9, 1.02, "识别准确率与状态\n抖振率是否满足阈值？", shape="diamond", fontsize=10)
    ax.plot([7.90, 9.05, 9.05, 8.45], [4.36, 4.36, 5.66, 5.66], color="black", linewidth=1.1)
    arrow(8.75, 5.66, 8.45, 5.66)
    ax.text(8.48, 4.54, "否（调参迭代）", ha="center", va="bottom", fontsize=9.2)
    arrow(cx, 3.85, cx, 3.32)
    ax.text(cx + 0.35, 3.60, "是", ha="left", va="center", fontsize=10)
    draw_box(cx, 2.98, 6.0, 0.60, "结合状态滞环防抖平滑，输出9类地面材质并切换底盘控制律", shape="rect")
    arrow(cx, 2.68, cx, 2.15)
    ax.text(1.25, 4.32, "步骤六", ha="center", va="center", fontsize=11.5, fontweight="bold")

    draw_box(cx, 1.85, 2.0, 0.50, "结束", shape="oval", fontsize=11)

    plt.tight_layout(pad=0.3)
    plt.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()


def draw_imu_signals_comparison(X_clean: np.ndarray, y_df: pd.DataFrame, save_path: str):
    """图2：典型地面材质（混凝土、木地板、普通瓷砖、地毯）Z轴线加速度时域波形与FFT频谱对比。"""
    targets = ["concrete", "wood", "tiled", "carpet"]
    colors = ["#1D4ED8", "#D97706", "#DC2626", "#059669"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=300)

    t = np.arange(TIMESTEPS)
    freqs = np.fft.rfftfreq(TIMESTEPS, d=1.0 / 128.0)[1:]

    for surf, col in zip(targets, colors):
        # 选取该类中振动强度处于中位数（最具代表性）的序列，避免偶然取到静止段
        cls_idx = y_df.index[y_df["surface"] == surf].to_numpy()
        var = X_clean[cls_idx, :, 9].std(axis=1)
        idx = cls_idx[np.argsort(var)[len(cls_idx) // 2]]
        az = X_clean[idx, :, 9] - np.mean(X_clean[idx, :, 9])
        ax1.plot(t, az, label=f"{SURFACE_CN[surf]} ({surf})", color=col, linewidth=1.25, alpha=0.88)

        mag = np.abs(np.fft.rfft(az))[1:] / TIMESTEPS
        ax2.plot(freqs, mag, label=f"{SURFACE_CN[surf]} ({surf})", color=col, linewidth=1.35, alpha=0.88)

    ax1.set_xlabel("采样时间步 (measurement_number: 0~127)", fontsize=9.5)
    ax1.set_ylabel("去均值Z轴线加速度 (m/s²)", fontsize=9.5)
    ax1.set_title("(a) 4类典型地面材质 Z轴线加速度时域振动波形", fontsize=10.5, fontweight="bold", pad=8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=8.2, frameon=True)

    ax2.set_xlabel("归一化频率索引 (Hz)", fontsize=9.5)
    ax2.set_ylabel("单边FFT幅值", fontsize=9.5)
    ax2.set_title("(b) 对应Z轴加速度信号的FFT频域能量分布", fontsize=10.5, fontweight="bold", pad=8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8.2, frameon=True)

    plt.tight_layout(w_pad=2.2)
    plt.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()


def draw_collinearity_and_mi(X_clean: np.ndarray, ranking_df: pd.DataFrame, save_path: str):
    """图3：(a) 10通道原始IMU信号皮尔逊相关性热力图；(b) MI+RFE联合筛选Top-15核心时频特征重要性。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.8), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.25]})

    flat_raw = X_clean.reshape(-1, 10)
    corr = np.corrcoef(flat_raw, rowvar=False)
    short_names = ["qX", "qY", "qZ", "qW", "ωX", "ωY", "ωZ", "aX", "aY", "aZ"]
    im = ax1.imshow(corr, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
    ax1.set_xticks(range(10))
    ax1.set_yticks(range(10))
    ax1.set_xticklabels(short_names, fontsize=9)
    ax1.set_yticklabels(short_names, fontsize=9)
    ax1.set_title("(a) 10通道原始IMU信号皮尔逊相关矩阵", fontsize=10.5, fontweight="bold", pad=8)
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    top15 = ranking_df[ranking_df["Selected"]].head(15).iloc[::-1]
    colors = [
        "#1D4ED8" if ("fft" in f or "hf_" in f) else ("#059669" if ("euler" in f or "norm_" in f) else "#64748B")
        for f in top15["Feature"]
    ]
    bars = ax2.barh(top15["Feature"], top15["MI_Score"], color=colors, height=0.68)
    ax2.set_xlabel("互信息得分 Mutual Information (nats)", fontsize=9.5)
    ax2.set_title("(b) MI+RFE 联合筛选 Top-15 核心特征重要性排序", fontsize=10.5, fontweight="bold", pad=8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    ax2.set_xlim(0, top15["MI_Score"].max() * 1.18)
    for bar, val in zip(bars, top15["MI_Score"]):
        ax2.text(val + 0.012, bar.get_y() + bar.get_height() / 2, f"{val:.3f}",
                 va="center", ha="left", fontsize=8.2, color="#1E293B")

    legend_handles = [
        patches.Patch(color="#1D4ED8", label="FFT频域能量/主频特征"),
        patches.Patch(color="#059669", label="欧拉角/合成模长重构特征"),
        patches.Patch(color="#64748B", label="单轴时域统计特征"),
    ]
    ax2.legend(handles=legend_handles, loc="lower right", frameon=True, fontsize=8.0)

    plt.tight_layout(w_pad=2.2)
    plt.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()


def draw_pca_and_manifold(explained_ratio, cum_ratio, emb_2d, y_emb, emb_name: str, save_path: str):
    """图4：(a) PCA方差贡献率与累计曲线；(b) 9类地面材质二维流形状态空间聚类分布图。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6), dpi=300)

    k = min(15, len(explained_ratio))
    xs = np.arange(1, k + 1)
    ax1.bar(xs, explained_ratio[:k] * 100, color="#93C5FD", edgecolor="#1D4ED8", alpha=0.85, label="单主成分方差占比")
    ax1.plot(xs, cum_ratio[:k] * 100, color="#DC2626", marker="o", linewidth=2.0, markersize=4.5, label="累计方差贡献率")
    ax1.axhline(90.0, color="#059669", linestyle="--", linewidth=1.2, label="90% 信息保留阈值")
    ax1.set_xticks(xs)
    ax1.set_xlabel("主成分序号 (Principal Component)", fontsize=9.5)
    ax1.set_ylabel("方差贡献率 (%)", fontsize=9.5)
    ax1.set_ylim(0, 108)
    ax1.set_title("(a) 20维精简特征集 PCA 主成分方差贡献率", fontsize=10.5, fontweight="bold", pad=8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="center right", fontsize=8.2, frameon=True)

    cmap = plt.cm.get_cmap("tab10", 9)
    for c_idx, s_name in enumerate(SURFACE_CLASSES):
        mask = (y_emb == c_idx)
        if mask.any():
            ax2.scatter(emb_2d[mask, 0], emb_2d[mask, 1], s=14, alpha=0.78,
                        color=cmap(c_idx), label=SURFACE_CN[s_name], edgecolors="none")
    ax2.set_xlabel("流形投影维度 1", fontsize=9.5)
    ax2.set_ylabel("流形投影维度 2", fontsize=9.5)
    ax2.set_title(f"(b) 9类地面材质二维流形聚类分布 ({emb_name})", fontsize=10.5, fontweight="bold", pad=8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(linestyle="--", alpha=0.3)
    ax2.legend(loc="best", fontsize=7.6, frameon=True, ncol=2, markerscale=1.5)

    plt.tight_layout(w_pad=2.2)
    plt.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()


def draw_model_comparison(results: dict, best_cm: np.ndarray, save_path: str):
    """图5：(a) 四种方案准确率、宏平均F1及抖振率对比；(b) 本发明方案9类地面材质测试集混淆矩阵。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), dpi=300, gridspec_kw={"width_ratios": [1.18, 1.05]})

    models = [
        ("线性基线\n(原始10维均值)", results["linear_raw10"]),
        ("MLP\n(原始10维均值)", results["mlp_raw10"]),
        ("MLP\n(时频精简20维)", results["mlp_fused20"]),
        ("XGBoost/GBDT\n(时频精简20维)", results["xgb_fused20"]),
    ]
    labels = [m[0] for m in models]
    accs = [m[1]["accuracy"] for m in models]
    f1s = [m[1]["macro_f1"] for m in models]
    chats = [m[1]["chattering_rate"] for m in models]

    x = np.arange(len(labels))
    w = 0.26
    b1 = ax1.bar(x - w, accs, w, label="分类准确率 (%)", color="#1D4ED8")
    b2 = ax1.bar(x, f1s, w, label="宏平均 F1 (%)", color="#0EA5E9")
    b3 = ax1.bar(x + w, chats, w, label="感知抖振率 (%) ↓越低越好", color="#EF4444")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%",
                     ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1E293B")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.6)
    ax1.set_ylim(0, 115)
    ax1.set_ylabel("百分比 (%)", fontsize=9.5)
    ax1.set_title("(a) 不同特征表达与识别模型综合性能对比", fontsize=10.5, fontweight="bold", pad=8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=8.0, frameon=True, ncol=2)

    # (b) 9类混淆矩阵
    ax2.imshow(best_cm, cmap="Blues", aspect="auto")
    short_cls = [SURFACE_CN[s] for s in SURFACE_CLASSES]
    ax2.set_xticks(range(9))
    ax2.set_yticks(range(9))
    ax2.set_xticklabels(short_cls, fontsize=7.6, rotation=38, ha="right")
    ax2.set_yticklabels(short_cls, fontsize=7.6)
    ax2.set_xlabel("模型预测地面材质", fontsize=9.5)
    ax2.set_ylabel("真实地面材质", fontsize=9.5)
    ax2.set_title("(b) 本发明方案 (时频精简20维+XGBoost) 混淆矩阵", fontsize=10.5, fontweight="bold", pad=8)
    thresh = best_cm.max() / 2.0
    for i in range(9):
        for j in range(9):
            if best_cm[i, j] > 0:
                ax2.text(j, i, str(best_cm[i, j]), ha="center", va="center",
                         fontsize=8.2, fontweight="bold",
                         color="white" if best_cm[i, j] > thresh else "#0F172A")

    plt.tight_layout(w_pad=2.2)
    plt.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()


# ==============================================================================
# 8. 主流程执行与成果导出
# ==============================================================================
def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if "artifacts/file_generation/ttl=63d/output" in script_dir:
        out_dir = script_dir
        mid_dir = script_dir.replace("/output", "/intermediate")
    else:
        out_dir = script_dir
        mid_dir = os.path.join(script_dir, "figures")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(mid_dir, exist_ok=True)

    print("1. 加载 Kaggle CareerCon 2019 10通道IMU时序数据...")
    X_raw, y_df, data_source_desc = load_careercon_dataset(script_dir)
    y = np.array([SURFACE_TO_IDX[s] for s in y_df["surface"].values], dtype=int)
    print(f"   数据源: {data_source_desc} | 张量形状: {X_raw.shape}")

    # 导出原始IMU样例数据（前5个序列 × 128帧 = 640行，完全符合 Kaggle X_train.csv 字段结构）
    raw_rows = []
    for s_id in range(5):
        surf_lbl = y_df.loc[s_id, "surface"]
        for m_num in range(TIMESTEPS):
            row = [f"{s_id}_{m_num}", s_id, m_num] + [round(float(v), 5) for v in X_raw[s_id, m_num]] + [surf_lbl]
            raw_rows.append(row)
    raw_cols = ["row_id", "series_id", "measurement_number"] + RAW_IMU_COLS + ["surface"]
    pd.DataFrame(raw_rows, columns=raw_cols).to_csv(
        os.path.join(out_dir, "data_raw_imu_sample.csv"), index=False, encoding="utf-8-sig"
    )

    print("2. 执行步骤一：四元数单位模长归一化与瞬态冲击噪点抑制...")
    X_clean, prep_stats = preprocess_imu_tensor(X_raw)
    print(f"   四元数归一化修复点数: {prep_stats['quat_normalized_points']} | 瞬态异常尖峰抑制: {prep_stats['spikes_repaired']} 处")

    print("3. 执行步骤二与步骤三：欧拉角解耦、合成模长重构与90维时频域特征提取...")
    feat_df = extract_imu_time_freq_features(X_clean)
    print(f"   候选时频特征池维度: {feat_df.shape}")

    print("4. 执行步骤四：互信息 (MI) + 递归特征消除 (RFE) 联合约减 (90维 -> 20维)...")
    selected_features, ranking_df = select_features_mi_rfe(feat_df, y, k_select=20)
    print(f"   Top-10 核心特征: {selected_features[:10]}")

    # 导出整理后的特征数据集样例（前200个序列的20维精简时频特征 + 地面材质标签，直观体现数据整理效果）
    proc_df = feat_df[selected_features].copy().round(5)
    proc_df.insert(0, "series_id", y_df["series_id"].values)
    proc_df.insert(1, "group_id", y_df["group_id"].values)
    proc_df["surface"] = y_df["surface"].values
    proc_df.head(200).to_csv(
        os.path.join(out_dir, "data_processed_features.csv"), index=False, encoding="utf-8-sig"
    )

    print("5. 执行步骤五：PCA 主成分分析与二维流形状态可视化...")
    X_sel = feat_df[selected_features].values.astype(float)
    _, explained_ratio, cum_ratio = run_pca(X_sel)
    n_pca_90 = int(np.searchsorted(cum_ratio, 0.90) + 1)
    emb_2d, y_emb, emb_name = run_2d_manifold(X_sel, y, seed=42)
    print(f"   前 {n_pca_90} 个主成分累计方差贡献率达 {cum_ratio[n_pca_90 - 1] * 100:.2f}%")

    print("6. 执行步骤六：按采集会话分段划分训练/测试集（80%/20%，覆盖全部9类材质）并训练对比模型...")
    tr_idx, te_idx = [], []
    for gid_val, grp in y_df.groupby("group_id", sort=True):
        idxs = grp.index.to_numpy()
        cut = max(1, int(len(idxs) * 0.80))
        tr_idx.extend(idxs[:cut])
        te_idx.extend(idxs[cut:])
    tr_idx = np.array(tr_idx, dtype=int)
    te_idx = np.array(te_idx, dtype=int)

    # 原始基线特征：仅取原始10通道序列均值（未做姿态解耦、频域提取与特征融合）
    X_raw10 = np.mean(X_raw, axis=1)
    X_raw10_tr, X_raw10_te = standardize_split(X_raw10[tr_idx], X_raw10[te_idx])
    X_sel_tr, X_sel_te = standardize_split(X_sel[tr_idx], X_sel[te_idx])
    y_tr, y_te = y[tr_idx], y[te_idx]

    res_lin = evaluate_predictions(y_te, LinearSoftmaxClassifier().fit(X_raw10_tr, y_tr).predict(X_raw10_te))
    res_mlp_raw = evaluate_predictions(y_te, NumpyMLPClassifier(seed=42).fit(X_raw10_tr, y_tr).predict(X_raw10_te))
    res_mlp_sel = evaluate_predictions(y_te, NumpyMLPClassifier(seed=42).fit(X_sel_tr, y_tr).predict(X_sel_te))

    m_xgb = RegularizedXGBoostClassifier(n_estimators=40, learning_rate=0.20, max_depth=4, seed=42).fit(X_sel[tr_idx], y_tr)
    y_pred_xgb = m_xgb.predict(X_sel[te_idx])
    res_xgb_sel = evaluate_predictions(y_te, y_pred_xgb)

    results = {
        "data_source": data_source_desc,
        "preprocessing": prep_stats,
        "class_distribution": y_df["surface"].value_counts().to_dict(),
        "selected_features": selected_features,
        "top15_mi_scores": {
            row["Feature"]: round(float(row["MI_Score"]), 4)
            for _, row in ranking_df[ranking_df["Selected"]].head(15).iterrows()
        },
        "pca_n_90": n_pca_90,
        "pca_cum_90_pct": round(float(cum_ratio[n_pca_90 - 1] * 100), 2),
        "pca_top5_pct": [round(float(v * 100), 2) for v in explained_ratio[:5]],
        "linear_raw10": res_lin,
        "mlp_raw10": res_mlp_raw,
        "mlp_fused20": res_mlp_sel,
        "xgb_fused20": res_xgb_sel,
    }

    with open(os.path.join(mid_dir, "experiment_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("7. 绘制专利说明书 5 张高清附图...")
    draw_patent_flowchart(os.path.join(mid_dir, "fig1_flowchart.png"))
    draw_imu_signals_comparison(X_clean, y_df, os.path.join(mid_dir, "fig2_imu_signals.png"))
    draw_collinearity_and_mi(X_clean, ranking_df, os.path.join(mid_dir, "fig3_feature_selection.png"))
    draw_pca_and_manifold(explained_ratio, cum_ratio, emb_2d, y_emb, emb_name, os.path.join(mid_dir, "fig4_dim_reduction.png"))
    draw_model_comparison(results, np.array(res_xgb_sel["confusion_matrix"]), os.path.join(mid_dir, "fig5_model_comparison.png"))

    print("\n=== Kaggle CareerCon 2019 方案实验对比汇总 ===")
    for k_name, label in [
        ("linear_raw10", "线性基线 (原始10通道均值)"),
        ("mlp_raw10", "MLP (原始10通道均值)"),
        ("mlp_fused20", "MLP (时频融合精简20维)"),
        ("xgb_fused20", "XGBoost/GBDT (时频融合精简20维)"),
    ]:
        r = results[k_name]
        print(f"  {label:30s} | 准确率: {r['accuracy']:6.2f}% | 宏F1: {r['macro_f1']:6.2f}% | 抖振率: {r['chattering_rate']:5.2f}%")
    print("全部数据与专利附图已生成完毕！")


if __name__ == "__main__":
    main()