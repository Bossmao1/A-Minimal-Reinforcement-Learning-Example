from pathlib import Path  # 用 Path 统一处理文件路径，跨平台更稳。

import numpy as np  # Q 表用 numpy 数组存储和计算会更直观。


class QLearningAgent:
    """
    一个最小可读的 Q-learning 智能体。

    这个类只负责算法侧的事情，不关心环境内部怎么实现。
    它只假设：
    1. 状态是离散的 state_id。
    2. 动作是离散的 action_id。
    3. 环境会把交互结果按 (next_state, reward, done, info) 返回。
    """

    def __init__(
        self,
        num_states,
        num_actions,
        alpha=0.1,
        gamma=0.99,
        epsilon=1.0,
        epsilon_decay=0.995,
        epsilon_min=0.05,
        seed=None,
    ):
        """
        初始化智能体。

        参数说明：
        - num_states: 状态总数，例如 5x5 网格就是 25。
        - num_actions: 动作总数，这个项目固定为 4。
        - alpha: 学习率，控制“新经验”覆盖“旧估计”的速度。
        - gamma: 折扣因子，控制对未来奖励的重视程度。
        - epsilon: 初始探索率，越大越偏向随机探索。
        - epsilon_decay: 每个 episode 结束后 epsilon 的衰减系数。
        - epsilon_min: epsilon 的最小值，避免探索完全消失。
        - seed: 随机种子，方便复现实验。
        """
        self.num_states = num_states  # 保存状态数，后面初始化 Q 表和保存模型时会用到。
        self.num_actions = num_actions  # 保存动作数，后面选动作时会用到。
        self.alpha = alpha  # 学习率。
        self.gamma = gamma  # 折扣因子。
        self.epsilon = epsilon  # 当前探索率，会随着训练逐步衰减。
        self.epsilon_decay = epsilon_decay  # 探索率衰减倍数。
        self.epsilon_min = epsilon_min  # 探索率下界。

        # Q 表的形状是 (状态数, 动作数)。
        # q_table[s, a] 表示：在状态 s 下执行动作 a 的当前价值估计。
        self.q_table = np.zeros((num_states, num_actions), dtype=np.float64)

        # 用独立的随机数生成器，而不是全局随机状态。
        # 这样更容易控制复现，也更清楚随机性来自哪里。
        self.rng = np.random.default_rng(seed)

    def select_action(self, state, explore=True):
        """
        在给定状态下选择动作。

        - 训练时 explore=True：使用 epsilon-greedy。
        - 评估时 explore=False：只走贪心动作，不再探索。
        """
        # 如果当前处于训练模式，并且随机数落在 epsilon 范围内，
        # 就随机选一个动作做探索。
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.num_actions))

        # 否则走当前 Q 表认为最优的动作。
        return self.greedy_action(state)

    def greedy_action(self, state):
        """
        返回当前状态下的贪心动作。

        所谓贪心，就是选 Q 值最大的动作。
        如果有多个动作并列最大，则在这些最优动作中随机挑一个，
        避免总是机械地偏向编号更小的动作。
        """
        q_values = self.q_table[state]  # 取出当前状态这一行，对应 4 个动作的 Q 值。
        max_q = np.max(q_values)  # 找出当前状态下最大的 Q 值。
        best_actions = []
        for i, q in enumerate(q_values):# 找出所有并列最优动作的编号。
            if np.isclose(q, max_q):
                best_actions.append(i) 
        return int(self.rng.choice(best_actions))  # 在并列最优动作中随机选一个。

    def update(self, state, action, reward, next_state, done):
        """
        用一条经验做一次 Q-learning 更新。

        经验包含五个元素：
        - state: 当前状态 s
        - action: 当前动作 a
        - reward: 执行动作后得到的即时奖励 r
        - next_state: 下一个状态 s'
        - done: 当前回合是否结束

        Q-learning 公式：
        Q[s, a] = Q[s, a] + alpha * (target - Q[s, a])
        """
        current_q = self.q_table[state, action]  # 先取出旧的 Q 值，作为被更新的对象。

        # 如果回合已经结束，就没有未来状态价值了，目标值只等于即时奖励。
        if done:
            target = reward
        else:
            # 如果回合没结束，就把“即时奖励 + 下一状态的最优未来价值”作为目标值。
            target = reward + self.gamma * np.max(self.q_table[next_state])

        # 按照 Q-learning 公式更新。
        # 这一步本质上是在让旧估计朝目标值靠近一点点。
        self.q_table[state, action] = current_q + self.alpha * (target - current_q)

    def decay_epsilon(self):
        """
        每个 episode 结束后衰减探索率
        训练前期多探索，训练后期少探索，是最常见的做法。
        """
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)  # 同时保证不低于最小值。

    def save(self, file_path):
        """
        把模型保存到本地。

        这里保存的不只是 Q 表，也保存主要超参数。
        好处是后续加载时，agent 本身的信息是完整的。
        """
        file_path = Path(file_path)  # 转成 Path 对象，方便后面统一处理。
        file_path.parent.mkdir(parents=True, exist_ok=True)  # 如果父目录不存在，就自动创建。

        # 使用 numpy 的 .npz 格式保存多个数组/标量，简单直接，适合教学项目。
        np.savez(
            file_path,
            q_table=self.q_table,  # 核心内容：Q 表本身。
            num_states=np.array(self.num_states),  # 状态数也一起保存，便于加载时校验和重建对象。
            num_actions=np.array(self.num_actions),  # 动作数。
            alpha=np.array(self.alpha),  # 学习率。
            gamma=np.array(self.gamma),  # 折扣因子。
            epsilon=np.array(self.epsilon),  # 当前 epsilon。
            epsilon_decay=np.array(self.epsilon_decay),  # epsilon 衰减系数。
            epsilon_min=np.array(self.epsilon_min),  # epsilon 下界。
        )

    @classmethod
    def load(cls, file_path, seed=None):
        """
        从本地加载模型，返回一个新的 QLearningAgent 实例。

        这样训练脚本和运行脚本可以完全分开：
        - train.py 负责训练并保存
        - run.py 负责加载并运行
        """
        file_path = Path(file_path)  # 转成 Path 对象，方便统一处理路径。

        # 用 np.load 打开 .npz 文件，读取保存时写入的内容。
        with np.load(file_path) as data:
            agent = cls(
                num_states=int(data["num_states"]),  # 先恢复状态数。
                num_actions=int(data["num_actions"]),  # 再恢复动作数。
                alpha=float(data["alpha"]),  # 恢复学习率。
                gamma=float(data["gamma"]),  # 恢复折扣因子。
                epsilon=float(data["epsilon"]),  # 恢复当前探索率。
                epsilon_decay=float(data["epsilon_decay"]),  # 恢复探索率衰减系数。
                epsilon_min=float(data["epsilon_min"]),  # 恢复探索率下界。
                seed=seed,  # 随机种子可以由加载方决定。
            )
            agent.q_table = data["q_table"].copy()  # 把保存下来的 Q 表拷贝回 agent。

        return agent  # 返回完整恢复好的智能体实例。

