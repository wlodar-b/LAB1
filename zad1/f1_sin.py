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

# Funkcja do interpolacji
def f1(x):
    return np.sin(x)

# Generowanie punktów oryginalnych
x_orig = generate_points(N, x_min, x_max, distribution="uniform")
y_orig = f1(x_orig)

plt.figure(figsize=(10, 6))

# 1. Rysowanie funkcji teoretycznej (gładka czarna linia)
# Generujemy gęstą siatkę punktów tylko do narysowania ładnej "czarnej linii"
x_smooth = np.linspace(x_min, x_max, 1000)
plt.plot(x_smooth, f1(x_smooth), 'k-', label='oryginał', linewidth=1.5)

# 2. Rysowanie próbek (czerwone kropki)
plt.plot(x_orig, y_orig, 'r.', label='próbki', markersize=8)

# 3. Iteracja po jądrach i dodawanie linii interpolacji do tego samego wykresu
for kernel, kname in zip(kernels, kernel_names):
    
    # Aby wykres był czytelny (jak na wzorze), rysujemy linię dla największej rozdzielczości (multiplier=10)
    target_multiplier = 10 
    
    x_new = np.linspace(x_min, x_max, N * target_multiplier)
    y_new = interpolate(x_orig, y_orig, x_new, kernel)
    
    # Obliczenie błędu 
    y_true = f1(x_new)
    error = mse(y_true, y_new)
    print(f"Jądro: {kname}, multiplikator: {target_multiplier}x, MSE: {error:.6f}")

    # Dodanie linii do wykresu
    plt.plot(x_new, y_new, label=f'interp {kname}')

plt.title('Interpolacja: f1(x)=sin(x)')
plt.xlabel('t')
plt.ylabel('f(t)')
plt.legend()
plt.grid(True)

# Zapis wykresu
save_path = os.path.join(output_dir, "porownanie_jader.png")
plt.savefig(save_path, dpi=300, bbox_inches='tight')
print(f"✅ Zapisano wykres zbiorczy: {save_path}")

plt.show()