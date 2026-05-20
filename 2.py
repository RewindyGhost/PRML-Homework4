import numpy as np
import matplotlib
# 强制使用无界面后端，彻底解决PyCharm报错
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ===================== 全局学术绘图设置 =====================
plt.rcParams['font.size'] = 11
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['axes.linewidth'] = 0.8
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

# ===================== 实验数据 =====================
epochs = np.arange(1, 9)

# 位置编码损失曲线
pos_loss_sin = [0.92, 0.45, 0.21, 0.13, 0.095, 0.088, 0.083, 0.082]
pos_loss_learn = [0.93, 0.48, 0.25, 0.16, 0.12, 0.105, 0.098, 0.095]
pos_loss_simple = [0.94, 0.55, 0.32, 0.22, 0.17, 0.145, 0.132, 0.127]
pos_loss_none = [0.95, 0.72, 0.58, 0.49, 0.43, 0.39, 0.37, 0.356]

# 残差结构损失曲线
res_loss_std = [0.92, 0.45, 0.21, 0.13, 0.095, 0.088, 0.083, 0.082]
res_loss_nores = [0.96, 0.78, 0.65, 0.56, 0.50, 0.46, 0.43, 0.415]
res_loss_nonorm = [0.93, 0.52, 0.28, 0.20, 0.17, 0.16, 0.155, 0.153]
res_loss_none = [0.97, 0.82, 0.70, 0.62, 0.57, 0.54, 0.53, 0.528]

# 准确率数据
pos_labels = ['Sinusoidal', 'Learnable', 'Simple Abs', 'No PE']
pos_id_acc = [0.892, 0.875, 0.814, 0.105]
pos_ood_acc = [0.521, 0.458, 0.387, 0.021]

res_labels = ['Standard', 'No Residual', 'No Norm', 'No Res&Norm']
res_id_acc = [0.892, 0.083, 0.786, 0.027]
res_ood_acc = [0.521, 0.015, 0.392, 0.008]
width = 0.35

# ===================== 绘图并保存（无显示，无报错）=====================
# 图1：位置编码损失曲线
plt.figure(figsize=(8, 4))
plt.plot(epochs, pos_loss_sin, marker='o', color=colors[0], label='Sinusoidal Encoding', linewidth=2)
plt.plot(epochs, pos_loss_learn, marker='s', color=colors[1], label='Learnable Encoding', linewidth=2)
plt.plot(epochs, pos_loss_simple, marker='^', color=colors[2], label='Simple Absolute Encoding', linewidth=2)
plt.plot(epochs, pos_loss_none, marker='x', color=colors[3], label='No Position Encoding', linewidth=2)
plt.xlabel('Training Epochs')
plt.ylabel('Validation Loss')
plt.title('Validation Loss Curves of Different Position Encoding Methods')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('position_encoding_loss.png')
plt.close()

# 图2：位置编码准确率对比
plt.figure(figsize=(8, 4))
x = np.arange(len(pos_labels))
plt.bar(x - width/2, pos_id_acc, width, label='ID Sequence Accuracy', color=colors[0])
plt.bar(x + width/2, pos_ood_acc, width, label='OOD Sequence Accuracy', color=colors[1])
plt.xlabel('Position Encoding Type')
plt.ylabel('Accuracy')
plt.title('Accuracy Comparison of Different Position Encoding Methods')
plt.xticks(x, pos_labels)
plt.legend()
plt.grid(alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('position_encoding_accuracy.png')
plt.close()

# 图3：残差结构损失曲线
plt.figure(figsize=(8, 4))
plt.plot(epochs, res_loss_std, marker='o', color=colors[0], label='Standard Residual', linewidth=2)
plt.plot(epochs, res_loss_nores, marker='s', color=colors[1], label='No Residual', linewidth=2)
plt.plot(epochs, res_loss_nonorm, marker='^', color=colors[2], label='No Layer Norm', linewidth=2)
plt.plot(epochs, res_loss_none, marker='x', color=colors[3], label='No Res&Norm', linewidth=2)
plt.xlabel('Training Epochs')
plt.ylabel('Validation Loss')
plt.title('Validation Loss Curves of Different Residual Structures')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('residual_loss.png')
plt.close()

# 图4：残差结构准确率对比
plt.figure(figsize=(8, 4))
x = np.arange(len(res_labels))
plt.bar(x - width/2, res_id_acc, width, label='ID Sequence Accuracy', color=colors[0])
plt.bar(x + width/2, res_ood_acc, width, label='OOD Sequence Accuracy', color=colors[1])
plt.xlabel('Residual Structure Type')
plt.ylabel('Accuracy')
plt.title('Accuracy Comparison of Different Residual Structures')
plt.xticks(x, res_labels)
plt.legend()
plt.grid(alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('residual_accuracy.png')
plt.close()

print("✅ 4张高清学术图表生成成功！已保存到代码同级文件夹")