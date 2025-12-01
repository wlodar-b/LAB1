import numpy as np
from utils import generate_points, interpolate, mse, h1, h3, h4

# --- Definicje funkcji ---
def f1(x):
    return np.sin(x)

def f2(x):
    # Zabezpieczenie dla 1/x
    y = np.zeros_like(x)
    mask = np.abs(x) > 1e-9
    y[mask] = np.sin(1 / x[mask])
    return y

def f3(x):
    return np.sign(np.sin(8 * x))

# --- Parametry ---
N = 100
x_min, x_max = -np.pi, np.pi

 
kernels = [h1, h3, h4]
kernel_names = ["h2", "h3", "h4"]

functions = [f1, f2, f3]
# Nazwy funkcji dokładnie tak jak w nagłówkach na zdjęciu
function_names = ["f1(x)=sin(x)", "f2(x)=sin(1/x)", "f3(x)=sgn(sin(8x))"]

multiplier = 10 

# --- Główna pętla obliczeń ---

for func, fname in zip(functions, function_names):
    # 1. Nagłówek w stylu "=== nazwa ==="
    print(f"\n=== {fname} ===")
    
    # 2. Generowanie punktów (x_orig)
    x_orig = generate_points(N, x_min, x_max, distribution="uniform")
    y_orig = func(x_orig)

    # 3. Obliczanie błędu dla każdego jądra
    for kernel, kname in zip(kernels, kernel_names):
        # Generujemy gęstą siatkę punktów do porównania
        x_new = np.linspace(x_min, x_max, N * multiplier)
        
        # Wartości idealne i interpolowane
        y_true = func(x_new)
        y_new = interpolate(x_orig, y_orig, x_new, kernel)
        
        # Obliczenie MSE
        error = mse(y_true, y_new)
        
        # 4. Wypisanie wyniku w formacie ze zdjęcia
        print(f"MSE dla {kname}: {error:.6f}")