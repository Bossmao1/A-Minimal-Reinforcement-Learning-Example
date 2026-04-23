import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import time
import config

class GridWorldEnv:
    """
    最小可运行强化学习项目 - GridWorld 环境
    网格大小: 5x5
    起点: (0, 0)
    终点: (4, 4)
    障碍: (1, 1), (2, 1), (3, 3)
    """
    def __init__(self):
        self.width = 5
        self.height = 5
        self.start_pos = (0, 0)
        self.goal_pos = (4, 4)
        self.obstacles = [(1, 1), (2, 1), (3, 3)]
        self.max_steps = 500
        
        # 内部状态记录
        self.current_pos = self.start_pos
        self.step_count = 0
        self.path = [] # 记录智能体走过的路径，用于可视化辅助
        
    def pos_to_state(self, pos):
        """
        将 (x, y) 坐标转换为离散的 state_id
        规则: state = x * width + y
        """
        x, y = pos
        return x * self.width + y
        
    def state_to_pos(self, state):
        """
        将离散的 state_id 转换为 (x, y) 坐标
        """
        x = state // self.width
        y = state % self.width
        return (x, y)
        
    def reset(self):
        """
        重置环境状态
        返回: 初始的 state_id
        """
        self.current_pos = self.start_pos
        self.step_count = 0
        self.path = [self.current_pos]
        return self.pos_to_state(self.current_pos)
        
    def _get_next_pos(self, pos, action):
        """
        内部辅助函数：计算给定动作后的理论下一个位置
        注意：设定左上角为 (0,0)，x 表示横轴(列)，y 表示纵轴(行)
        0 = up    (y - 1)
        1 = down  (y + 1)
        2 = left  (x - 1)
        3 = right (x + 1)
        """
        x, y = pos
        if action == 0:   # up
            y -= 1
        elif action == 1: # down
            y += 1
        elif action == 2: # left
            x -= 1
        elif action == 3: # right
            x += 1
        return (x, y)
        
    def step(self, action):
        """
        执行一步动作
        动作空间: 0=up, 1=down, 2=left, 3=right
        返回: next_state, reward, done, info
        """
        self.step_count += 1
        
        next_pos = self._get_next_pos(self.current_pos, action)
        x, y = next_pos
        
        # 1. 检查是否越界
        out_of_bounds = (x < 0 or x >= self.width or y < 0 or y >= self.height)
        # 2. 检查是否撞击障碍物
        hit_obstacle = next_pos in self.obstacles
        
        # 计算奖励和实际位置
        if out_of_bounds or hit_obstacle:
            # 撞墙或撞障碍，位置保持不变
            reward = -0.1
            next_pos = self.current_pos
        elif next_pos == self.goal_pos:
            # 到达终点
            reward = 10.0
        else:
            # 普通移动
            reward = -0.01
            
        # 更新记录
        self.current_pos = next_pos
        self.path.append(self.current_pos)
        
        # 判断终止条件：到达终点 或 步数耗尽
        done = (self.current_pos == self.goal_pos) or (self.step_count >= self.max_steps)
        info = {
            "pos": self.current_pos,
            "steps": self.step_count,
            "hit_wall_or_obstacle": out_of_bounds or hit_obstacle
        }
        
        return self.pos_to_state(self.current_pos), reward, done, info
        
    def get_agent_pos(self):
        """辅助函数：获取当前智能体位置"""
        return self.current_pos
        
    def render(self, mode="human"):
        """
        可视化环境
        mode="human": 终端字符输出
        mode="rgb_array": 使用 matplotlib 绘制网格，适合动态 rollout
        """
        if mode == "human":
            print(f"--- Step: {self.step_count} ---")
            for y in range(self.height):
                row_str = ""
                for x in range(self.width):
                    pos = (x, y)
                    if pos == self.current_pos:
                        row_str += "A " # Agent
                    elif pos == self.goal_pos:
                        row_str += "G " # Goal
                    elif pos in self.obstacles:
                        row_str += "# " # Obstacle
                    else:
                        row_str += ". " # Empty
                print(row_str)
            print()
            
        elif mode == "rgb_array":
            self._render_matplotlib()
            
    def _render_matplotlib(self):
        """内部辅助：使用 matplotlib 画出动态网格"""
        grid = np.zeros((self.height, self.width))
        
        # 0:空地, 1:障碍, 2:起点, 3:终点, 4:Agent
        for x, y in self.obstacles: grid[y, x] = 1
        sx, sy = self.start_pos; grid[sy, sx] = 2
        gx, gy = self.goal_pos; grid[gy, gx] = 3
        cx, cy = self.current_pos; grid[cy, cx] = 4
        
        cmap = mcolors.ListedColormap(['white', 'black', 'lightblue', 'green', 'red'])
        bounds = [0, 1, 2, 3, 4, 5]
        norm = mcolors.BoundaryNorm(bounds, cmap.N)
        
        plt.ion() # 打开交互模式，用于动态刷新
        plt.clf()
        plt.imshow(grid, cmap=cmap, norm=norm)
        
        # 画出明显的网格线
        plt.grid(which='major', axis='both', linestyle='-', color='gray', linewidth=1)
        plt.xticks(np.arange(-0.5, self.width, 1), [])
        plt.yticks(np.arange(-0.5, self.height, 1), [])
        
        # 绘制走过的路径连线
        if len(self.path) > 1:
            px = [p[0] for p in self.path]
            py = [p[1] for p in self.path]
            plt.plot(px, py, color='blue', alpha=0.5, linewidth=2, marker='.', markersize=5)
            
        plt.title(f"GridWorld - Step: {self.step_count}")
        plt.pause(0.1) # 短暂暂停以刷新帧

if __name__ == "__main__":
    # 最小自测示例，执行随机动作跑 10 步
    env = GridWorldEnv()
    state = env.reset()
    
    print("===== 初始化状态 =====")
    env.render(mode="human")
    
    action_names = ["UP", "DOWN", "LEFT", "RIGHT"]
    
    print("===== 开始随机游走 =====")
    rewardall=0
    for i in range(100):
        # 随机选择一个动作
        action = np.random.randint(0, 4)
        
        # 与环境交互
        next_state, reward, done, info = env.step(action)
        rewardall+=reward
        print(f"Action: {action_names[action]} | Reward: {rewardall} | Done: {done} | Info: {info}")
        
        # 演示终端可视化
        env.render(mode="human")
        # 如果你想看 matplotlib 画的图，可以解开下方注释：
        # env.render(mode="rgb_array")
        
        if done:
            print("Episode 已结束！")
            break
