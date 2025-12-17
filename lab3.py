import numpy as np
import matplotlib.pyplot as plt
import time

#Дискретне перетворення Фур'є
def dft(x):
    N = len(x)
    X = []
    add_ops = 0
    mul_ops = 0
    for k in range(N):
        s = 0
        for n in range(N):
            s += x[n] * np.exp(-2j * np.pi * k * n / N)
            add_ops += 1
            mul_ops += 1
        X.append(s)
    return np.array(X), add_ops, mul_ops

# Швидке перетворення Фур'є
def fft(x):
    N = len(x)
    if N <= 1:
        return x, 0, 0

    X_even, add_e, mul_e = fft(x[::2])
    X_odd, add_o, mul_o = fft(x[1::2])

    X = np.zeros(N, dtype=complex)
    add_ops = add_e + add_o
    mul_ops = mul_e + mul_o

    for k in range(N // 2):
        t = np.exp(-2j * np.pi * k / N) * X_odd[k]
        X[k] = X_even[k] + t
        X[k + N // 2] = X_even[k] - t
        add_ops += 2
        mul_ops += 1
    return X, add_ops, mul_ops

#Генерація тестового сигналу
N = 14  
t = np.linspace(0, 1, N, endpoint=False)
x = np.sin(2 * np.pi * 3 * t) + 0.5 * np.sin(2 * np.pi * 5 * t)

# Обчислення ДПФ 
start_dft = time.time()
X_dft, add_dft, mul_dft = dft(x)
time_dft = time.time() - start_dft

# Обчислення ШПФ
start_fft = time.time()
X_fft, add_fft, mul_fft = fft(x)
time_fft = time.time() - start_fft

# Порівняння результатів
print("=== Порівняння ДПФ та ШПФ ===")
print(f"Кількість точок N = {N}")
print(f"Час ДПФ: {time_dft:.6f} c")
print(f"Час ШПФ: {time_fft:.6f} c\n")

print(f"Кількість операцій (ДПФ): додавань = {add_dft}, множень = {mul_dft}")
print(f"Кількість операцій (ШПФ): додавань = {add_fft}, множень = {mul_fft}\n")

print("Різниця між результатами ДПФ і ШПФ:", np.allclose(X_dft, X_fft))

#Побудова графіків 
freqs = np.fft.fftfreq(N, d=1/N)

plt.figure(figsize=(12, 8))

# Початковий сигнал
plt.subplot(3, 1, 1)
plt.plot(t, x, 'b-o')
plt.title("Початковий сигнал (у часовій області)")
plt.xlabel("Час, с")
plt.ylabel("Амплітуда")
plt.grid(True)

# Амплітудний спектр ДПФ
plt.subplot(3, 1, 2)
plt.stem(freqs, np.abs(X_dft))
plt.title("Амплітудний спектр (ДПФ)")
plt.xlabel("Частота, Гц")
plt.ylabel("|X(k)|")
plt.grid(True)

# Амплітудний спектр ШПФ
plt.subplot(3, 1, 3)
plt.stem(freqs, np.abs(X_fft), linefmt='r', markerfmt='ro')
plt.title("Амплітудний спектр (ШПФ)")
plt.xlabel("Частота, Гц")
plt.ylabel("|X(k)|")
plt.grid(True)

plt.tight_layout()
plt.show()