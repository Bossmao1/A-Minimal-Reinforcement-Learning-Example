from pathlib import Path  # 用 Path 统一管理项目中的文件路径。


# 当前文件所在目录就是这个最小项目的根目录。
BASE_DIR = Path(__file__).resolve().parent


# =========================
# 训练轮数与日志设置
# =========================

NUM_EPISODES = 500  # 一共训练多少个 episode。
LOG_INTERVAL = 50  # 每训练多少轮打印一次日志。
MOVING_AVERAGE_WINDOW = 20  # 画 reward 曲线时，滑动平均窗口大小。
RANDOM_SEED = 42  # 固定随机种子，方便复现实验结果。


# =========================
# Q-learning 超参数
# =========================

ALPHA = 0.1  # 学习率，越大更新越快，但也可能更不稳定。
GAMMA = 0.99  # 折扣因子，越接近 1 越重视未来奖励。
EPSILON = 1.0  # 初始探索率，训练刚开始时尽量多探索。
EPSILON_DECAY = 0.995  # 每个 episode 结束后，epsilon 乘上的衰减系数。
EPSILON_MIN = 0.05  # epsilon 的最小值，防止后期完全不探索。


# =========================
# 输出文件路径
# =========================

MODEL_DIR = BASE_DIR / "models"  # 专门存放模型文件的目录。
MODEL_PATH = MODEL_DIR / "q_learning_agent.npz"  # 默认模型保存路径。
REWARD_FIGURE_PATH = BASE_DIR / "training_rewards.png"  # reward 曲线图片默认保存路径。

