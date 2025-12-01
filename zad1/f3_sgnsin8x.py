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

# Funkcja do interpolacji f3
def f3(x):
    return np.sign(np.sin(8 * x))

# Generowanie punktów oryginalnych
x_orig = generate_points(N, x_min, x_max, distribution="uniform")
y_orig = f3(x_orig)


# TWORZENIE JEDNEGO WSPÓLNEGO WYKRESU
plt.figure(figsize=(10, 6))

# 1. Rysowanie funkcji teoretycznej (gładka czarna linia)
# Dla fali prostokątnej potrzebujemy bardzo dużej rozdzielczości (5000), 
# aby pionowe zbocza wyglądały pionowo.
x_smooth = np.linspace(x_min, x_max, 5000)
plt.plot(x_smooth, f3(x_smooth), 'k-', label='oryginał', linewidth=1.5)

# 2. Rysowanie próbek (czerwone kropki)
plt.plot(x_orig, y_orig, 'r.', label='próbki', markersize=8)

# 3. Iteracja po jądrach i dodawanie linii interpolacji do tego samego wykresu
for kernel, kname in zip(kernels, kernel_names):
    
    # Używamy najwyższego mnożnika (10x), aby linie interpolowane były gładkie
    target_multiplier = 10
    
    x_new = np.linspace(x_min, x_max, N * target_multiplier)
    y_new = interpolate(x_orig, y_orig, x_new, kernel)
    
    # Obliczenie błędu 
    y_true = f3(x_new)
    error = mse(y_true, y_new)
    print(f"Jądro: {kname}, multiplikator: {target_multiplier}x, MSE: {error:.6f}")

    # Dodanie linii do wykresu
    # alpha=0.8 dodaje lekką przezroczystość, bo linie mogą się na siebie nakładać
    plt.plot(x_new, y_new, label=f'interp {kname}', alpha=0.8, linewidth=2)


#  FORMATOWANIE I ZAPIS
plt.title('Interpolacja f3(x) = sgn(sin(8x)) - porównanie jąder')
plt.xlabel('x')
plt.ylabel('y')
plt.legend(loc='upper right')
plt.grid(True)
plt.ylim(-1.5, 1.5) # Ograniczenie Y dla czytelności

# Zapis wykresu
save_path = os.path.join(output_dir, "f3_porownanie_jader.png")
plt.savefig(save_path, dpi=300, bbox_inches='tight')
print(f"✅ Zapisano wykres zbiorczy: {save_path}")

plt.show()