import numpy as np

def zmniejsz_srednia(obraz, step_y, step_x, N_norm):
    
    h, w = obraz.shape
    
    nowe_h = h // step_y
    nowe_w = w // step_x
    
    wynik = np.zeros((nowe_h, nowe_w))

    # Pętle po mniejszych wymiarach
    for y in range(nowe_h):
        for x in range(nowe_w):
            # Obliczamy współrzędne startowe w oryginalnym obrazie
            start_y = y * step_y
            start_x = x * step_x
            
            # Wycinamy fragment (patch) z oryginału
            patch = obraz[start_y : start_y + step_y, start_x : start_x + step_x]
            
            # Liczymy średnią z wycinka
            wynik[y, x] = np.mean(patch)
            
    return wynik

def zmniejsz_maxpool(obraz, k_y, k_x):
    
    h, w = obraz.shape
    
    nowe_h = h // k_y
    nowe_w = w // k_x
    
    wynik = np.zeros((nowe_h, nowe_w))

    for y in range(nowe_h):
        for x in range(nowe_w):
            start_y = y * k_y
            start_x = x * k_x
            
            patch = obraz[start_y : start_y + k_y, start_x : start_x + k_x]
            
            # Wybieramy wartość maksymalną z wycinka
            wynik[y, x] = np.max(patch)
            
    return wynik

def interpolacja_1d(zrodlo_x, zrodlo_y, cel_x, funkcja_jadra):
    
    # Zakładamy równomierne próbkowanie, więc delta to po prostu różnica sąsiadów
    delta_x = zrodlo_x[1] - zrodlo_x[0] if len(zrodlo_x) > 1 else 1.0
    
    # Obliczamy odległość każdego punktu docelowego od punktów źródłowych
    args = (cel_x[:, np.newaxis] - zrodlo_x[np.newaxis, :]) / delta_x
    
    # Obliczamy wagi za pomocą przekazanej funkcji jądra (np. trójkątnej)
    macierz_wag = funkcja_jadra(args)
    
    # Normalizacja wag (żeby suma wag wynosiła 1)
    suma_wag = macierz_wag.sum(axis=1)
    suma_wag[suma_wag == 0] = 1.0 
    
    # Mnożenie macierzy wag przez wartości pikseli
    return np.dot(macierz_wag, zrodlo_y) / suma_wag

def skaluj_jadro(obraz, docelowe_wymiary, funkcja_jadra):
    """
    Powiększa obraz (interpolacja).
    """
    h_src, w_src = obraz.shape
    h_dst, w_dst = docelowe_wymiary

    # Tworzymy osie współrzędnych
    os_x_src = np.arange(w_src)
    os_y_src = np.arange(h_src)
    
    os_x_dst = np.linspace(0, w_src - 1, w_dst)
    os_y_dst = np.linspace(0, h_src - 1, h_dst)

    # 1. Interpolacja w poziomie (wierszami)
    bufor = np.zeros((h_src, w_dst))
    for r in range(h_src):
        bufor[r, :] = interpolacja_1d(os_x_src, obraz[r, :], os_x_dst, funkcja_jadra)

    # 2. Interpolacja w pionie (kolumnami) na wyniku z etapu 1
    obraz_wynikowy = np.zeros((h_dst, w_dst))
    for c in range(w_dst):
        obraz_wynikowy[:, c] = interpolacja_1d(os_y_src, bufor[:, c], os_y_dst, funkcja_jadra)

    return obraz_wynikowy

def oblicz_blad_mse(img_a, img_b):
    """
    Oblicza błąd średniokwadratowy.
    """
    roznica = img_a.astype(float) - img_b.astype(float)
    return np.mean(np.square(roznica))