import matplotlib.pyplot as plt  # 训练结束后用来画 reward 曲线。
import numpy as np  # 用来计算平均值和滑动平均。

import settings  # 所有训练相关超参数和路径都集中放在这里。
from agent import QLearningAgent  # 导入我们实现的 Q-learning 智能体。


# 动作编号必须和环境契约完全一致，不能改。
# 这里只是为了打印策略时更直观。
ACTION_SYMBOLS = {
    0: "^",  # 0 对应 up。
    1: "v",  # 1 对应 down。
    2: "<",  # 2 对应 left。
    3: ">",  # 3 对应 right。
}


def train(env, agent, num_episodes=500, log_interval=50):
    """
    训练主循环。

    这是强化学习里最核心的闭环：
    reset -> 选动作 -> step -> update -> 下一个状态 -> episode 结束
    """
    episode_rewards = []  # 用来记录每个 episode 的总奖励，后面画图会用到。

    # 外层循环表示训练多少个 episode。
    for episode in range(1, num_episodes + 1):
        state = env.reset()  # 每个 episode 开始前都要重置环境，并拿到初始 state_id。
        done = False  # done=False 表示当前回合还没结束。
        total_reward = 0.0  # 用来累计当前 episode 的总奖励。

        # 内层循环表示：在一个 episode 中不断和环境交互，直到 done=True。
        while not done:
            action = agent.select_action(state, explore=True)  # 训练阶段开启探索。
            next_state, reward, done, info = env.step(action)  # 与环境交互一步，严格按约定接收返回值。

            agent.update(state, action, reward, next_state, done)  # 用这一步经验更新 Q 表。

            state = next_state  # 状态推进：下一步要从 next_state 继续。
            total_reward += reward  # 把这一步奖励累加到当前 episode 的总奖励里。

        agent.decay_epsilon()  # 一个 episode 结束后，再衰减一次探索率。
        episode_rewards.append(total_reward)  # 保存本轮 episode 的总奖励。

        # 每隔固定轮数打印一次日志，方便观察训练是否在变好。
        if episode % log_interval == 0:
            recent_rewards = episode_rewards[-log_interval:]  # 取最近 log_interval 轮的奖励。
            avg_reward = float(np.mean(recent_rewards))  # 计算最近若干轮的平均奖励。
            print(
                f"Episode {episode:4d} | "
                f"avg_reward({log_interval}) = {avg_reward:.3f} | "
                f"epsilon = {agent.epsilon:.3f}"
            )

    return episode_rewards  # 返回完整奖励序列，方便后续画图或分析。


def plot_rewards(rewards, window=20, save_path=None):
    """
    画训练奖励曲线。

    为了让趋势更明显，图里会画两条线：
    1. 每个 episode 的原始 reward
    2. reward 的滑动平均
    """
    plt.figure(figsize=(10, 5))  # 新建一张图，并指定大小。
    plt.plot(rewards, label="Episode reward", alpha=0.6)  # 先画原始奖励曲线。

    # 只有当 reward 数量足够时，才计算滑动平均。
    if len(rewards) >= window:
        kernel = np.ones(window) / window  # 生成一个平均卷积核，例如 window=20 就是 20 项平均。
        moving_avg = np.convolve(rewards, kernel, mode="valid")  # 用卷积得到滑动平均序列。
        plt.plot(
            range(window - 1, len(rewards)),  # 横坐标要和滑动平均后的长度对齐。
            moving_avg,
            label=f"Moving average ({window})",
            linewidth=2,
        )

    plt.title("Q-learning Training Reward")  # 图标题。
    plt.xlabel("Episode")  # 横轴表示训练轮数。
    plt.ylabel("Total Reward")  # 纵轴表示每轮的总奖励。
    plt.legend()  # 显示图例。
    plt.tight_layout()  # 自动调整布局，避免标签挤压。

    # 如果传入了保存路径，就把图片保存到本地。
    if save_path is not None:
        plt.savefig(save_path, dpi=150)

    plt.show()  # 显示图像窗口。


def print_policy(env, agent):
    """
    把训练后的最终策略打印成一个 5x5 文本表格。

    这样做的好处是：
    不打开图，也能快速看出智能体学到了什么方向偏好。
    """
    print("\n===== Learned Policy =====")  # 打印一个简单标题，方便阅读终端输出。

    # 这里按 y 再按 x 遍历，是为了让打印结果更像正常的二维网格。
    for y in range(env.height):
        row_symbols = []  # 用来保存当前这一行每个格子的显示符号。

        for x in range(env.width):
            pos = (x, y)  # 先构造当前格子的坐标。

            if pos in getattr(env, "obstacles", []):
                row_symbols.append("#")  # 障碍格直接标成 #，不显示动作。
                continue

            if pos == getattr(env, "goal_pos", None):
                row_symbols.append("G")  # 终点格直接标成 G。
                continue

            state = env.pos_to_state(pos)  # 把坐标转换成环境统一使用的 state_id。
            best_action = agent.greedy_action(state)  # 查出当前状态下最优动作。
            row_symbols.append(ACTION_SYMBOLS[best_action])  # 把动作编号翻译成箭头。

        print(" ".join(row_symbols))  # 一整行拼起来打印。


def main():
    """
    训练脚本入口。

    这个脚本只负责：
    1. 创建环境
    2. 创建智能体
    3. 执行训练
    4. 保存模型
    5. 打印策略
    6. 保存并显示 reward 曲线

    已训练模型的运行，不放在这里，而是交给 run.py。
    """
    from env import GridWorldEnv  # 在入口里导入环境，保持文件职责更清楚。

    env = GridWorldEnv()  # 创建一个环境实例。
    num_states = env.width * env.height  # 对当前 GridWorld 来说，状态数就是宽乘高。
    num_actions = 4  # 动作数严格按项目约定固定为 4。

    agent = QLearningAgent(
        num_states=num_states,  # 把状态空间大小传给智能体。
        num_actions=num_actions,  # 把动作空间大小传给智能体。
        alpha=settings.ALPHA,  # 从 settings.py 读取学习率。
        gamma=settings.GAMMA,  # 从 settings.py 读取折扣因子。
        epsilon=settings.EPSILON,  # 初始探索率。
        epsilon_decay=settings.EPSILON_DECAY,  # 探索率衰减系数。
        epsilon_min=settings.EPSILON_MIN,  # 探索率下界。
        seed=settings.RANDOM_SEED,  # 随机种子。
    )

    rewards = train(
        env,
        agent,
        num_episodes=settings.NUM_EPISODES,  # 训练轮数从配置文件读取。
        log_interval=settings.LOG_INTERVAL,  # 日志打印间隔从配置文件读取。
    )

    agent.save(settings.MODEL_PATH)  # 把训练好的模型保存到本地。
    print_policy(env, agent)  # 在终端打印训练后的最终策略。
    plot_rewards(
        rewards,
        window=settings.MOVING_AVERAGE_WINDOW,  # 滑动平均窗口大小从配置文件读取。
        save_path=settings.REWARD_FIGURE_PATH,  # 奖励曲线图片保存路径。
    )

    print(f"\nModel saved to: {settings.MODEL_PATH}")  # 告诉用户模型保存到了哪里。
    print(f"Reward curve saved to: {settings.REWARD_FIGURE_PATH}")  # 告诉用户曲线图保存到了哪里。


if __name__ == "__main__":
    main()  # 只有直接运行 train.py 时，才执行训练入口。

