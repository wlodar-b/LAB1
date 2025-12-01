import matplotlib.pyplot as plt
from skimage import io
import numpy as np

# Import modułów
from kernels import (
    kernel_prostokatny_niesymetryczny, 
    kernel_najblizsze, 
    kernel_trojkatny
)
from utils2 import (
    zmniejsz_srednia, 
    zmniejsz_maxpool, 
    skaluj_jadro, 
    oblicz_blad_mse
)

NAZWA_PLIKU = "ptak.jpg"

def main():
    # --- 1. Wczytywanie i skalowanie (0-255) ---
    try:
        obraz_org = io.imread(NAZWA_PLIKU, as_gray=True)
        obraz_org = obraz_org * 255.0  # Skalowanie do zakresu 0-255
    except FileNotFoundError:
        print(f"Błąd: Nie znaleziono pliku {NAZWA_PLIKU}")
        return

    # --- 2. Parametry ---
    N_Y, N_X = 4, 4
    N_FACTOR = N_Y * N_X

    # --- 3. Redukcja (Pomniejszanie) ---
    img_mini = zmniejsz_srednia(obraz_org, step_y=N_Y, step_x=N_X, N_norm=N_FACTOR)

    # --- 4. Rekonstrukcja (Powiększanie 3 metodami) ---
    cel_ksztalt = obraz_org.shape
    
    # h1: Prostokątne
    img_h1 = skaluj_jadro(img_mini, cel_ksztalt, kernel_prostokatny_niesymetryczny)
    
    # h2: Najbliższe
    img_h2 = skaluj_jadro(img_mini, cel_ksztalt, kernel_najblizsze)
    
    # h3: Trójkątne
    img_h3 = skaluj_jadro(img_mini, cel_ksztalt, kernel_trojkatny)

    # --- 5. Błędy MSE ---
    mse_h1 = oblicz_blad_mse(obraz_org, img_h1)
    mse_h2 = oblicz_blad_mse(obraz_org, img_h2)
    mse_h3 = oblicz_blad_mse(obraz_org, img_h3)

    print("="*40)
    print("4.1 Wartości błędów MSE")
    print(f"Prostokątne (h1): MSE = {mse_h1:.4f}")
    print(f"Najbliższe (h2):  MSE = {mse_h2:.4f}")
    print(f"Trójkątne (h3):   MSE = {mse_h3:.4f}")
    print("="*40)

    # --- 6. WIZUALIZACJA (Układ jak na obrazkach) ---
    # Tworzymy 3 wiersze (po jednym dla każdej metody) i 3 kolumny
    fig, ax = plt.subplots(3, 3, figsize=(12, 12))
    
    # Przygotowanie opisów wymiarów
    txt_org = f"{obraz_org.shape[1]}x{obraz_org.shape[0]}"
    txt_mini = f"{img_mini.shape[1]}x{img_mini.shape[0]}"
    txt_rec = f"{img_h1.shape[1]}x{img_h1.shape[0]}"

    # --- Wiersz 1: Metoda Prostokątna (h1) ---
    # Kolumna 1: Oryginał
    ax[0, 0].imshow(obraz_org, cmap='gray', vmin=0, vmax=255)
    ax[0, 0].set_title(f"Oryginał\n{txt_org} pikseli")
    
    # Kolumna 2: Pomniejszony
    ax[0, 1].imshow(img_mini, cmap='gray', vmin=0, vmax=255)
    ax[0, 1].set_title(f"Pomniejszony 4x\n{txt_mini} pikseli")
    
    # Kolumna 3: Powiększony (h1)
    ax[0, 2].imshow(img_h1, cmap='gray', vmin=0, vmax=255)
    ax[0, 2].set_title(f"Powiększony 4x (h1 - Prostokątne)\n{txt_rec} pikseli")

    # --- Wiersz 2: Metoda Najbliższego Sąsiada (h2) ---
    ax[1, 0].imshow(obraz_org, cmap='gray', vmin=0, vmax=255)
    ax[1, 0].set_title(f"Oryginał\n{txt_org} pikseli")

    ax[1, 1].imshow(img_mini, cmap='gray', vmin=0, vmax=255)
    ax[1, 1].set_title(f"Pomniejszony 4x\n{txt_mini} pikseli")

    ax[1, 2].imshow(img_h2, cmap='gray', vmin=0, vmax=255)
    ax[1, 2].set_title(f"Powiększony 4x (h2 - Najbliższe)\n{txt_rec} pikseli")

    # --- Wiersz 3: Metoda Trójkątna (h3) ---
    ax[2, 0].imshow(obraz_org, cmap='gray', vmin=0, vmax=255)
    ax[2, 0].set_title(f"Oryginał\n{txt_org} pikseli")

    ax[2, 1].imshow(img_mini, cmap='gray', vmin=0, vmax=255)
    ax[2, 1].set_title(f"Pomniejszony 4x\n{txt_mini} pikseli")

    ax[2, 2].imshow(img_h3, cmap='gray', vmin=0, vmax=255)
    ax[2, 2].set_title(f"Powiększony 4x (h3 - Trójkątne)\n{txt_rec} pikseli")

    # Wyłącz osie dla wszystkich wykresów i dodaj odstępy
    for a in ax.flat:
        a.axis('off')
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()