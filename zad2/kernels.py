import numpy as np

def kernel_prostokatny_niesymetryczny(x):
    """
    h1: Jądro prostokątne niesymetryczne (zakres 0 do 1).
    Powoduje przesunięcie obrazu i duży błąd MSE.
    """
    wynik = np.zeros_like(x, dtype=float)
    maska = (x >= 0) & (x < 1.0)
    wynik[maska] = 1.0
    return wynik

def kernel_najblizsze(x):
    """
    h2: Jądro 'Najbliższe' (symetryczne -0.5 do 0.5).
    To jest poprawne matematycznie Nearest Neighbor.
    """
    wynik = np.zeros_like(x, dtype=float)
    maska = (x >= -0.5) & (x < 0.5)
    wynik[maska] = 1.0
    return wynik

# Pozostawiamy alias, aby stary kod też działał
kernel_prostokatny = kernel_najblizsze

def kernel_trojkatny(x):
    """
    h3: Jądro trójkątne (interpolacja liniowa).
    """
    abs_x = np.abs(x)
    return np.maximum(1.0 - abs_x, 0.0)