import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import mean_squared_error
import math
# 读取数据
df = pd.read_csv('Coastal Data System - Waves (Mooloolaba) 01-2017 to 06 - 2019.csv')
df.replace(-99.90, np.nan, inplace=True)
df.drop('Date/Time', axis=1, inplace=True)
df.dropna(inplace=True)
df.reset_index(drop=True, inplace=True)

# 数据分布可视化
plt.figure(figsize=(15, 10))
for i, column in enumerate(df.columns):
    plt.subplot(3, 3, i + 1)
    plt.hist(df[column].dropna(), bins=30, color='blue', alpha=0.7, label=f'{column} Histogram')
    plt.title(f'Distribution of {column}')
    plt.xlabel(column)
    plt.ylabel('Frequency')
    plt.legend()
plt.tight_layout()
plt.show()
# 相关性热图
plt.figure(figsize=(7, 7))
correlation_matrix = df.corr()
plt.imshow(correlation_matrix, cmap='coolwarm', interpolation='none')
plt.colorbar()
plt.xticks(np.arange(len(df.columns)), df.columns, rotation=90)
plt.yticks(np.arange(len(df.columns)), df.columns)
plt.title('Correlation Matrix')
plt.show()
# 数据标准化到 0-1
scaler = MinMaxScaler(feature_range=(0, 1))
data = scaler.fit_transform(df)
print('Scaled data shape:', data.shape)

# 分割训练集和测试集
train = data[:42000]
test = data[42000:]
print('Train data shape:', train.shape)
print('Test data shape:', test.shape)

# 准备数据：每30个样本作为输入，第31个样本作为输出
def prepare_data(data, seq_len):
    x_list, y_list = [], []
    for i in range(len(data) - seq_len):
        x_list.append(data[i:i+seq_len])
        y_list.append(data[i+seq_len])
    return np.array(x_list), np.array(y_list)

seq_len = 30
X_train, y_train = prepare_data(train, seq_len)
X_test, y_test = prepare_data(test, seq_len)

print('X_train shape:', X_train.shape)
print('y_train shape:', y_train.shape)
print('X_test shape:', X_test.shape)
print('y_test shape:', y_test.shape)
# 将数据转换为 PyTorch 的张量
X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.float32)

# 创建 PyTorch 数据加载器
batch_size = 200
train_dataset = TensorDataset(X_train, y_train)
test_dataset = TensorDataset(X_test, y_test)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# 定义 LSTM 模型
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(LSTMModel, self).__init__()
        self.lstm1 = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.lstm2 = nn.LSTM(hidden_size, hidden_size // 2, batch_first=True)
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(hidden_size // 2, output_size)

    def forward(self, x):
        out, _ = self.lstm1(x)
        out, _ = self.lstm2(out)
        out = self.dropout(out[:, -1, :])  # 取最后一个时间步的输出
        out = self.fc(out)
        return out

# 模型初始化
input_size = X_train.shape[2]
hidden_size = 32
output_size = y_train.shape[1]
model = LSTMModel(input_size, hidden_size, output_size)

# 定义损失函数和优化器
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# 训练模型
def train_model(model, train_loader, criterion, optimizer, num_epochs):
    model.train()
    for epoch in range(num_epochs):
        epoch_loss = 0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss/len(train_loader):.4f}')

num_epochs = 15
train_model(model, train_loader, criterion, optimizer, num_epochs)

# 测试模型
def evaluate_model(model, test_loader):
    model.eval()
    predictions, real_values = [], []
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            outputs = model(X_batch)
            predictions.append(outputs.numpy())
            real_values.append(y_batch.numpy())
    return np.vstack(predictions), np.vstack(real_values)

train_predictions, train_real = evaluate_model(model, train_loader)
test_predictions, test_real = evaluate_model(model, test_loader)

# 反标准化数据
train_predictions = scaler.inverse_transform(train_predictions)
train_real = scaler.inverse_transform(train_real)
test_predictions = scaler.inverse_transform(test_predictions)
test_real = scaler.inverse_transform(test_real)

# 计算 RMSE
def calculate_rmse(y_true, y_pred):
    scores = {}
    for i in range(y_true.shape[1]):
        scores[f'Feature {i+1}'] = math.sqrt(mean_squared_error(y_true[:, i], y_pred[:, i]))
    return scores

train_rmse = calculate_rmse(train_real, train_predictions)
test_rmse = calculate_rmse(test_real, test_predictions)

print('Train RMSE:', train_rmse)
print('Test RMSE:', test_rmse)
# 可视化训练和测试损失
plt.figure(figsize=(15, 5))

# 将 dict_values 转换为 list 以便绘图
train_rmse_values = list(train_rmse.values())
test_rmse_values = list(test_rmse.values())

# 训练 RMSE 的可视化
plt.subplot(1, 2, 1)
plt.plot(train_rmse_values, label='Train RMSE', marker='o')
plt.title('Train RMSE by Feature')
plt.xlabel('Feature Index')
plt.ylabel('RMSE')
plt.legend()

# 测试 RMSE 的可视化
plt.subplot(1, 2, 2)
plt.plot(test_rmse_values, label='Test RMSE', marker='o', color='red')
plt.title('Test RMSE by Feature')
plt.xlabel('Feature Index')
plt.ylabel('RMSE')
plt.legend()

# 显示图形
plt.tight_layout()
plt.show()
# 预测值与真实值的时间序列对比
plt.figure(figsize=(15, 10))
for i in range(train_real.shape[1]):
    plt.subplot(3, 2, i + 1)
    plt.plot(train_real[:100, i], label='Real', color='blue')
    plt.plot(train_predictions[:100, i], label='Predicted', color='orange')
    plt.title(f'Feature {i+1} Prediction vs Real (Train)')
    plt.legend()
plt.tight_layout()
plt.show()

plt.figure(figsize=(15, 10))
for i in range(test_real.shape[1]):
    plt.subplot(3, 2, i + 1)
    plt.plot(test_real[:100, i], label='Real', color='blue')
    plt.plot(test_predictions[:100, i], label='Predicted', color='orange')
    plt.title(f'Feature {i+1} Prediction vs Real (Test)')
    plt.legend()
plt.tight_layout()
plt.show()
