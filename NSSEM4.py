# 1. Анализ задачи и поиск датасета 
# Для демонстрации работы RNN я предлагаю использовать датасет международных
# авиапассажиров (International Airline Passengers) - это классический временной ряд с трендом и
# сезонностью. Данные содержат количество авиапассажиров помесячно с 1949 по 1960 год.
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error


np.random.seed(42)
tf.random.set_seed(42)

# 2. Загрузка и подготовка данных
# Загрузка данных (можно также загрузить с локального файла)
# Создадим синтетические данные, похожие на реальный датасет
def create_airline_dataset(n_points=144):
    """Создание синтетического датасета авиапассажиров"""
    time = np.arange(n_points)
    trend = 100 + 0.5 * time
    seasonality = 20 * np.sin(2 * np.pi * time / 12)
    noise = np.random.normal(0, 5, n_points)
    data = trend + seasonality + noise
    return data


data = create_airline_dataset(144)  # 12 лет по 12 месяцев


plt.figure(figsize=(12, 6))
plt.plot(data, label='Количество пассажиров')
plt.title('Ежемесячные данные о пассажирах авиакомпании')
plt.xlabel('Месяц')
plt.ylabel('Пассажиры (тыс.)')
plt.legend()
plt.grid(True)
plt.show()

#3. Предобработка данных

scaler = MinMaxScaler(feature_range=(0, 1))
data_scaled = scaler.fit_transform(data.reshape(-1, 1)).flatten()


def create_sequences(data, seq_length):
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i + seq_length])
        y.append(data[i + seq_length])
    return np.array(X), np.array(y)


SEQ_LENGTH = 12 
X, y = create_sequences(data_scaled, SEQ_LENGTH)

train_size = int(len(X) * 0.8)
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

print(f"Размер обучающей выборки: {X_train.shape}")
print(f"Размер тестовой выборки: {X_test.shape}")

#4. Создание модели RNN

def create_rnn_model(seq_length, n_units=50):
    model = Sequential([
        SimpleRNN(n_units, activation='tanh', return_sequences=False, 
                 input_shape=(seq_length, 1)),
        Dense(1)
    ])
    
    model.compile(optimizer='adam', 
                  loss='mse', 
                  metrics=['mae'])
    return model

model = create_rnn_model(SEQ_LENGTH, n_units=50)
model.summary()

#5. Обучение модели

history = model.fit(
    X_train, y_train,
    epochs=100,
    batch_size=16,
    validation_split=0.1,
    verbose=1
)

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Loss функции')
plt.xlabel('Эпоха')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(history.history['mae'], label='Train MAE')
plt.plot(history.history['val_mae'], label='Validation MAE')
plt.title('MAE метрики')
plt.xlabel('Эпоха')
plt.ylabel('MAE')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

#6. Проверка работоспособности и оценка

y_pred_train = model.predict(X_train)
y_pred_test = model.predict(X_test)


y_train_inv = scaler.inverse_transform(y_train.reshape(-1, 1)).flatten()
y_pred_train_inv = scaler.inverse_transform(y_pred_train).flatten()
y_test_inv = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
y_pred_test_inv = scaler.inverse_transform(y_pred_test).flatten()


train_mse = mean_squared_error(y_train_inv, y_pred_train_inv)
train_mae = mean_absolute_error(y_train_inv, y_pred_train_inv)
test_mse = mean_squared_error(y_test_inv, y_pred_test_inv)
test_mae = mean_absolute_error(y_test_inv, y_pred_test_inv)

print("Результаты обучения:")
print(f"Обучающая выборка - MSE: {train_mse:.2f}, MAE: {train_mae:.2f}")
print(f"Тестовая выборка - MSE: {test_mse:.2f}, MAE: {test_mae:.2f}")


plt.figure(figsize=(15, 10))


plt.subplot(2, 1, 1)
plt.plot(range(len(y_train_inv)), y_train_inv, label='Фактические значения', alpha=0.7)
plt.plot(range(len(y_pred_train_inv)), y_pred_train_inv, label='Предсказания RNN', alpha=0.7)
plt.title('Обучающая выборка: Факт vs Предсказание')
plt.xlabel('Временной шаг')
plt.ylabel('Пассажиры (тыс.)')
plt.legend()
plt.grid(True)


plt.subplot(2, 1, 2)
plt.plot(range(len(y_test_inv)), y_test_inv, label='Фактические значения', alpha=0.7)
plt.plot(range(len(y_pred_test_inv)), y_pred_test_inv, label='Предсказания RNN', alpha=0.7)
plt.title('Тестовая выборка: Факт vs Предсказание')
plt.xlabel('Временной шаг')
plt.ylabel('Пассажиры (тыс.)')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

#7. Дополнительный анализ: прогнозирование на несколько шагов вперед

def predict_future(model, last_sequence, n_steps, scaler):
    """Прогнозирование на несколько шагов вперед"""
    current_sequence = last_sequence.copy()
    predictions = []
    
    for _ in range(n_steps):
        current_input = current_sequence.reshape(1, SEQ_LENGTH, 1)
        next_pred = model.predict(current_input, verbose=0)[0, 0]
        
        predictions.append(next_pred)
        
        current_sequence = np.append(current_sequence[1:], next_pred)
    
    predictions = scaler.inverse_transform(np.array(predictions).reshape(-1, 1)).flatten()
    return predictions

last_sequence = data_scaled[-SEQ_LENGTH:]
future_pred = predict_future(model, last_sequence, 12, scaler)

plt.figure(figsize=(12, 6))

plt.plot(range(len(data)), data, label='Исторические данные', alpha=0.7)

future_range = range(len(data), len(data) + 12)
plt.plot(future_range, future_pred, 'r--', label='Прогноз на 12 месяцев', linewidth=2)

plt.axvline(x=len(data)-1, color='green', linestyle='--', alpha=0.5, label='Начало прогноза')
plt.title('Прогнозирование временного ряда с помощью Simple RNN')
plt.xlabel('Месяц')
plt.ylabel('Пассажиры (тыс.)')
plt.legend()
plt.grid(True)
plt.show()

#8. Эксперименты с разными архитектурами

def experiment_rnn_params(units_list, seq_lengths):
    results = []
    
    for units in units_list:
        for seq_len in seq_lengths:
            print(f"\nЭксперимент: units={units}, seq_length={seq_len}")
            
            X_exp, y_exp = create_sequences(data_scaled, seq_len)
            
            train_size = int(len(X_exp) * 0.8)
            X_train_exp, X_test_exp = X_exp[:train_size], X_exp[train_size:]
            y_train_exp, y_test_exp = y_exp[:train_size], y_exp[train_size:]
            
            X_train_exp = X_train_exp.reshape(-1, seq_len, 1)
            X_test_exp = X_test_exp.reshape(-1, seq_len, 1)
            
            model_exp = create_rnn_model(seq_len, units)
            history_exp = model_exp.fit(
                X_train_exp, y_train_exp,
                epochs=50,
                batch_size=16,
                validation_split=0.1,
                verbose=0
            )
            
            y_pred_test = model_exp.predict(X_test_exp, verbose=0)
            
            y_test_inv = scaler.inverse_transform(y_test_exp.reshape(-1, 1)).flatten()
            y_pred_inv = scaler.inverse_transform(y_pred_test).flatten()
            
            test_mse = mean_squared_error(y_test_inv, y_pred_inv)
            
            results.append({
                'units': units,
                'seq_length': seq_len,
                'test_mse': test_mse,
                'val_loss': min(history_exp.history['val_loss'])
            })
    
    return pd.DataFrame(results)

results_df = experiment_rnn_params([32, 50, 100], [6, 12, 24])
print("\nРезультаты экспериментов:")
print(results_df.sort_values('test_mse'))

