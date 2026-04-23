import settings  # 读取模型路径和随机种子配置。
from agent import QLearningAgent  # 导入可加载本地模型的智能体类。
from train import ACTION_SYMBOLS  # 复用 train.py 中定义的动作箭头映射，保持一致。


def evaluate(env, agent, render_mode="human", render_each_step=True):
    """
    用已经训练好的模型跑一个评估 episode。

    和训练最大的区别是：
    评估阶段不再探索，只走当前认为最优的动作。
    """
    state = env.reset()  # 先重置环境，拿到起点状态。
    done = False  # 回合开始时当然还没有结束。
    total_reward = 0.0  # 统计整局的总奖励。
    steps = 0  # 统计一共走了多少步。
    path = [env.state_to_pos(state)]  # 用坐标形式记录路径，显示会更直观。

    # 如果需要逐步渲染，就先显示 reset 后的初始画面。
    if render_each_step:
        env.render(mode=render_mode)

    # 只要回合没结束，就持续与环境交互。
    while not done:
        action = agent.select_action(state, explore=False)  # 评估时关闭探索，只用贪心策略。
        next_state, reward, done, info = env.step(action)  # 与环境交互一步。

        state = next_state  # 更新当前状态。
        total_reward += reward  # 累加奖励。
        steps += 1  # 步数加一。
        path.append(env.state_to_pos(state))  # 把新位置追加到路径里。

        # 如果需要逐步渲染，就把这一步后的环境再显示出来。
        if render_each_step:
            env.render(mode=render_mode)

    reached_goal = getattr(env, "goal_pos", None) == env.state_to_pos(state)  # 判断最后是否真的到了终点。

    print("\n===== Evaluation Result =====")  # 打印评估结果标题。
    print(f"Total reward : {total_reward:.3f}")  # 打印总奖励。
    print(f"Steps        : {steps}")  # 打印总步数。
    print(f"Reached goal : {reached_goal}")  # 打印是否到达终点。
    print(f"Path         : {path}")  # 打印完整路径。

    return {
        "total_reward": total_reward,  # 方便调用方后续做程序化处理。
        "steps": steps,
        "reached_goal": reached_goal,
        "path": path,
    }


def print_policy(env, agent):
    """
    打印加载后的策略。

    这样在真正跑环境之前，先确认模型学出来的大致方向是合理的。
    """
    print("\n===== Loaded Policy =====")  # 打印标题，区分于训练时的策略输出。

    for y in range(env.height):  # 按网格的行遍历。
        row_symbols = []  # 保存当前这一行的显示符号。

        for x in range(env.width):  # 按网格的列遍历。
            pos = (x, y)  # 当前格子的坐标。

            if pos in getattr(env, "obstacles", []):
                row_symbols.append("#")  # 障碍直接显示 #。
                continue

            if pos == getattr(env, "goal_pos", None):
                row_symbols.append("G")  # 终点直接显示 G。
                continue

            state = env.pos_to_state(pos)  # 先把坐标转成离散 state_id。
            row_symbols.append(ACTION_SYMBOLS[agent.greedy_action(state)])  # 查出最优动作并转成箭头。

        print(" ".join(row_symbols))  # 打印当前这一整行。


def main():
    """
    运行脚本入口。

    这个脚本只负责推理/演示：
    1. 检查模型文件是否存在
    2. 加载本地模型
    3. 打印策略
    4. 在环境中跑一局评估
    """
    from env import GridWorldEnv  # 在入口里导入环境，职责更清楚。

    # 如果模型文件还不存在，就直接报错并提示先训练。
    if not settings.MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {settings.MODEL_PATH}\n"
            "Please run `python train.py` first to train and save the model."
        )

    env = GridWorldEnv()  # 创建环境实例。
    agent = QLearningAgent.load(settings.MODEL_PATH, seed=settings.RANDOM_SEED)  # 从本地加载训练好的模型。

    print_policy(env, agent)  # 先把加载到的策略打印出来。
    evaluate(env, agent, render_mode="human", render_each_step=True)  # 再真正运行一局并渲染过程。


if __name__ == "__main__":
    main()  # 只有直接运行 run.py 时，才执行演示入口。

