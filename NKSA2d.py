import numpy as np
import matplotlib.pyplot as plt

# 定义NK模型适应度函数
def NK_fitness(solution, N, K, subfunction_matrix):
    fitness = 0
    for i in range(N):
        # 提取与当前变量相关的决策
        related_vars = solution[subfunction_matrix[i]]
        fitness += np.sin(np.sum(related_vars))  # 使用正弦函数表示复杂依赖
    return fitness / N  # 返回归一化适应度值

# 生成随机的子函数矩阵（表示每个变量的K个相关变量）
def generate_subfunction_matrix(N, K):
    subfunction_matrix = []
    for i in range(N):
        indices = np.random.choice(N, K + 1, replace=False)  # 包括自己
        subfunction_matrix.append(indices)
    return subfunction_matrix

# 模拟退火算法与NK模型结合
def simulated_annealing_nk(N, K, num_steps, initial_temp, cooling_rate, subfunction_matrix):
    # 随机初始化解
    current_solution = np.random.uniform(-10, 10, N)
    current_fitness = NK_fitness(current_solution, N, K, subfunction_matrix)
    temperature = initial_temp
    fitness_values = [current_fitness]  # 存储每一步的适应度值

    for _ in range(num_steps):
        # 生成一个随机邻居解
        step_size = np.random.uniform(-1, 1, size=N)
        new_solution = current_solution + step_size
        new_fitness = NK_fitness(new_solution, N, K, subfunction_matrix)

        # 接受新解的概率计算
        if new_fitness > current_fitness:  # 更优解直接接受
            accept = True
        else:  # 较差解按概率接受
            delta = new_fitness - current_fitness
            accept = np.random.rand() < np.exp(delta / temperature)

        if accept:
            current_solution = new_solution
            current_fitness = new_fitness

        fitness_values.append(current_fitness)  # 记录当前适应度值

        # 降温
        temperature *= cooling_rate

    return fitness_values

# 参数设置
N = 17                 # 决策变量数量
K = 4                  # 变量之间的依赖程度
num_steps = 200        # 最大探索步数
initial_temp = 10      # 初始温度
cooling_rate = 0.95    # 降温速率

# 生成子函数矩阵
subfunction_matrix = generate_subfunction_matrix(N, K)

# 生成多条路径的适应度值变化
fitness_paths = [simulated_annealing_nk(N, K, num_steps, initial_temp, cooling_rate, subfunction_matrix) for _ in range(3)]

# 绘制二维山地图（时间 vs 适应度）
plt.figure(figsize=(12, 8))

# 为每条路径绘制折线图
colors = ['red', 'blue', 'green']
labels = ['Path 1', 'Path 2', 'Path 3']

for i, fitness_values in enumerate(fitness_paths):
    plt.plot(range(len(fitness_values)), fitness_values, color=colors[i], linestyle='-', marker='o', markersize=4, label=labels[i])

# 添加图形信息
plt.title(f'N = {N}, K = {K}', fontsize=16)
plt.xlabel('Time', fontsize=14)
plt.ylabel('Fitness Value', fontsize=14)
plt.legend(fontsize=12)
plt.grid(True, linestyle='--', alpha=0.6)

# 显示图形
plt.tight_layout()
plt.savefig("C:/Users/zwz/Desktop/nksimulate.png", dpi=300, bbox_inches='tight', transparent=True)
plt.show()

