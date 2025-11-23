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

# 模拟退火算法
def simulated_annealing_nk(N, K, num_steps, initial_temp, cooling_rate, subfunction_matrix):
    current_solution = np.random.uniform(-10, 10, N)
    current_fitness = NK_fitness(current_solution, N, K, subfunction_matrix)
    temperature = initial_temp
    fitness_values = [current_fitness]
    temperatures = [temperature]  # 记录每一步的温度

    for _ in range(num_steps):
        step_size = np.random.uniform(-1, 1, size=N)
        new_solution = current_solution + step_size
        new_fitness = NK_fitness(new_solution, N, K, subfunction_matrix)

        if new_fitness > current_fitness:
            accept = True
        else:
            delta = new_fitness - current_fitness
            accept = np.random.rand() < np.exp(delta / temperature)

        if accept:
            current_solution = new_solution
            current_fitness = new_fitness

        fitness_values.append(current_fitness)
        temperatures.append(temperature)

        temperature *= cooling_rate

    return fitness_values, temperatures

# 参数设置
N = 6
K = 2
num_steps = 300
initial_temps = np.linspace(1, 250, 300)  # 多组初始温度
cooling_rate = 0.95  # 固定冷却速率
subfunction_matrix = generate_subfunction_matrix(N, K)

# 存储适应度结果
fitness_matrix = np.zeros((len(initial_temps), num_steps + 1))

for i, temp in enumerate(initial_temps):
    fitness_values, _ = simulated_annealing_nk(N, K, num_steps, temp, cooling_rate, subfunction_matrix)
    fitness_matrix[i, :] = fitness_values

# 绘制热力图
plt.figure(figsize=(12, 8))
plt.imshow(fitness_matrix, aspect='auto', cmap='viridis', extent=[0, num_steps, initial_temps[-1], initial_temps[0]])
plt.colorbar(label='Fitness Value')
plt.title(f'N = {N}, K = {K}', fontsize=16)
plt.xlabel('Time Steps', fontsize=14)
plt.ylabel('Initial Temperature', fontsize=14)
plt.grid(False)



# 保存并显示热力图
plt.tight_layout()
plt.savefig("C:/Users/zwz/Desktop/satemperature.png", dpi=300, bbox_inches='tight', transparent=True)
plt.show()
