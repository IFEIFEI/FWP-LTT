import numpy as np
import matplotlib.pyplot as plt

# 定义NK模型适应度函数
def NK_fitness(solution, N, K, subfunction_matrix):
    fitness = 0
    for i in range(N):
        related_vars = solution[subfunction_matrix[i]]
        fitness += np.sin(np.sum(related_vars))  # 使用正弦函数表示复杂依赖
    return fitness / N  # 返回归一化适应度值

# 生成随机的子函数矩阵
def generate_subfunction_matrix(N, K):
    subfunction_matrix = []
    for i in range(N):
        indices = np.random.choice(N, K + 1, replace=False)
        subfunction_matrix.append(indices)
    return subfunction_matrix

# 贪婪算法
def greedy_algorithm_nk(N, K, num_steps, step_size, subfunction_matrix):
    current_solution = np.random.uniform(-10, 10, N)
    current_fitness = NK_fitness(current_solution, N, K, subfunction_matrix)
    fitness_values = [current_fitness]

    for _ in range(num_steps):
        step = np.random.uniform(-step_size, step_size, size=N)  # 限制步长范围
        new_solution = current_solution + step
        new_fitness = NK_fitness(new_solution, N, K, subfunction_matrix)

        # 贪婪选择：仅接受更优解
        if new_fitness > current_fitness:
            current_solution = new_solution
            current_fitness = new_fitness

        fitness_values.append(current_fitness)

    return fitness_values

# 参数设置
N = 50
K = 45
num_steps = 300
step_sizes = np.linspace(0.00000001, 1.5, 300)  # 多组步长范围
subfunction_matrix = generate_subfunction_matrix(N, K)

# 存储适应度结果
fitness_matrix = np.zeros((len(step_sizes), num_steps + 1))

for i, step_size in enumerate(step_sizes):
    fitness_values = greedy_algorithm_nk(N, K, num_steps, step_size, subfunction_matrix)
    fitness_matrix[i, :] = fitness_values

# 绘制热力图
plt.figure(figsize=(12, 8))
plt.imshow(fitness_matrix, aspect='auto', cmap='viridis', extent=[0, num_steps, step_sizes[-1], step_sizes[0]])
plt.colorbar(label='Fitness Value')
plt.title(f'N = {N}, K = {K}', fontsize=16)
plt.xlabel('Time Steps', fontsize=14)
plt.ylabel('Step Size', fontsize=14)
plt.grid(False)

# 保存并显示热力图
plt.tight_layout()
plt.savefig("C:/Users/zwz/Desktop/greedy_heatmap_step_size.png", dpi=300, bbox_inches='tight', transparent=True)
plt.show()
