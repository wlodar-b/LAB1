import numpy as np
import matplotlib.pyplot as plt
import os
from utils import generate_points, interpolate, mse, h1, h3, h4

# Parametry
N = 100
x_min, x_max = -np.pi, np.pi
multipliers = [2, 4, 10]
kernels = [h1, h3, h4]
kernel_names = ["h1", "h3", "h4"]

# Folder na wykresy
output_dir = r"C:\Users\wloda\Desktop\LAB2\zad1\images"
os.makedirs(output_dir, exist_ok=True)

# Funkcja do interpolacji f2
def f2(x):
    y = np.zeros_like(x)
    mask = x != 0  # unikamy dzielenia przez zero
    y[mask] = np.sin(1 / x[mask])
    return y

# Generowanie punktów oryginalnych
x_orig = generate_points(N, x_min, x_max, distribution="uniform")
y_orig = f2(x_orig)

# ==========================================
# 🔹 TWORZENIE JEDNEGO WSPÓLNEGO WYKRESU
# ==========================================
plt.figure(figsize=(10, 6))

# 1. Rysowanie funkcji teoretycznej (gładka czarna linia)
# Dla sin(1/x) dajemy więcej punktów (2000), żeby ładnie uchwycić oscylacje w środku
x_smooth = np.linspace(x_min, x_max, 2000)
plt.plot(x_smooth, f2(x_smooth), 'k-', label='oryginał', linewidth=1.0)

# 2. Rysowanie próbek (czerwone kropki)
plt.plot(x_orig, y_orig, 'r.', label='próbki', markersize=8)

# 3. Iteracja po jądrach i dodawanie linii interpolacji do tego samego wykresu
for kernel, kname in zip(kernels, kernel_names):
    
    # Wybieramy największy mnożnik dla najlepszej jakości wizualnej na wspólnym wykresie
    target_multiplier = 10
    
    x_new = np.linspace(x_min, x_max, N * target_multiplier)
    y_new = interpolate(x_orig, y_orig, x_new, kernel)
    
    # Obliczenie błędu (dla informacji w konsoli)
    y_true = f2(x_new)
    error = mse(y_true, y_new)
    print(f"Jądro: {kname}, multiplikator: {target_multiplier}x, MSE: {error:.6f}")

    # Dodanie linii do wykresu
    plt.plot(x_new, y_new, label=f'interp {kname}')

# ==========================================
# 🔹 FORMATOWANIE I ZAPIS
# ==========================================
plt.title('Interpolacja f2(x) = sin(1/x) - porównanie jąder')
plt.xlabel('x')
plt.ylabel('y')
plt.legend(loc='upper right') # Legenda w rogu
plt.grid(True)
plt.ylim(-1.5, 1.5) # Opcjonalnie: lekkie ograniczenie Y, żeby wykres był czytelniejszy

# Zapis wykresu
save_path = os.path.join(output_dir, "f2_porownanie_jader.png")
plt.savefig(save_path, dpi=300, bbox_inches='tight')
print(f"✅ Zapisano wykres zbiorczy: {save_path}")

plt.show()