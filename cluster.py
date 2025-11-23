import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import Rbf
import matplotlib.pyplot as plt
import math

plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体（SimHei）支持中文
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题


def liquid_possibility_space_sampled(N, K, sample_size):
    """
    生成随机采样的 Liquid Possibility Space 的适应度值
    N: 总变量数
    K: 每个变量的耦合程度
    sample_size: 采样状态数
    返回：采样状态和对应的适应度值
    """
    # 随机生成样本状态 (sample_size x N)
    states = np.random.randint(0, 2, size=(sample_size, N))
    interactions = np.random.rand(N, K)  # 随机生成变量之间的耦合矩阵
    fitness_values = []

    for state in states:
        fitness = 0
        for i in range(N):
            # 与变量 i 相关的 K 个变量
            interacting_indices = (i + np.arange(K)) % N
            interaction_state = state[interacting_indices]
            # 模拟耦合变量的影响
            fitness += interactions[i, np.sum(interaction_state) % K]
        fitness_values.append(fitness / N)

    return states, np.array(fitness_values)


def interpolate_fitness_sampled(states, fitness_values, sample_size):
    """
    插值随机采样的 Liquid Possibility Space 的适应度值
    states: 采样的二进制状态
    fitness_values: 各状态的适应度值
    sample_size: 样本数量
    """
    # 创建随机采样的 2D 平面坐标 (假设每个状态用二维位置表示)

    X, Y = np.random.rand(sample_size), np.random.rand(sample_size)

    # 使用 RBF 插值平滑曲面
    rbf = Rbf(X, Y, fitness_values, function='multiquadric', smooth=0.1)
    Xi, Yi = np.linspace(0, 1, 100), np.linspace(0, 1, 100)
    Xi, Yi = np.meshgrid(Xi, Yi)
    Zi = rbf(Xi, Yi)

    return Xi, Yi, Zi


def plot_fitness_landscape_sampled(Xi, Yi, Zi, N, K, sample_size):
    """
    绘制随机采样 Liquid Possibility Space 的适应度景观
    """
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')

    # 设置背景为纯白色
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')

    surface = ax.plot_surface(Xi, Yi, Zi, cmap='viridis', edgecolor='none', alpha=0.9)


    # 关闭坐标轴刻度和标签
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.set_xlabel('')
    ax.set_ylabel('')
    ax.set_zlabel('')

    # 去掉网格线
    ax.grid(False)

    # 添加颜色条
    fig.colorbar(surface, shrink=0.5, aspect=10, label='Fitness Value')

    plt.show()


# 参数设置
N = 10        # 变量数
K = 3         # 耦合程度
sample_size = N*int(math.log(N,10))*K  # 采样状态数量

# 生成并可视化随机采样的 Liquid Possibility Space
states, fitness_values = liquid_possibility_space_sampled(N, K, sample_size)
Xi, Yi, Zi = interpolate_fitness_sampled(states, fitness_values, sample_size)
plot_fitness_landscape_sampled(Xi, Yi, Zi, N, K, sample_size)




