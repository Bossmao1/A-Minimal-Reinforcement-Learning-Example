"""
GridWorld 环境配置文件
全局配置提取至此，方便在不修改核心代码的情况下调整环境参数。
"""

# 网格尺寸
GRID_WIDTH = 5
GRID_HEIGHT = 5

# 起点与终点
START_POS = (0, 0)
GOAL_POS = (4, 4)

# 障碍物位置列表
OBSTACLES = [(1, 1), (2, 1), (3, 3)]

# 每个 Episode 的最大步数限制
MAX_STEPS = 50