"""Zadanie #1 - podstawy operacji na obrazach w Python."""

import urllib.request

import cv2
import matplotlib.pyplot as plt
import numpy as np

IMAGE_URL = "https://upload.wikimedia.org/wikipedia/commons/thumb/c/c7/Lemon-Whole-Split.jpg/960px-Lemon-Whole-Split.jpg"


def load_remote_image(url):
    # Wikimedia odrzuca zapytania bez nagłówka User-Agent (HTTP 403)
    request = urllib.request.Request(url, headers={"User-Agent": "ex1-image-processing/1.0"})
    with urllib.request.urlopen(request) as response:
        data = np.frombuffer(response.read(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Nie udało się zdekodować obrazu: {url}")
    # cv2 zwraca BGR, matplotlib oczekuje RGB
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


# 1. Wczytanie obrazu zdalnego
image = load_remote_image(IMAGE_URL)
height, width = image.shape[:2]

# 2. Wyświetlenie obrazu
plt.figure("Obraz oryginalny")
plt.imshow(image)
plt.title(f"Oryginał {width}x{height}")
plt.axis("off")

# 3. Zmniejszenie rozdzielczości o 50% i konwersja do skali szarości
resized = cv2.resize(image, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)

# 4. Obrót o 90 stopni
rotated = cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE)

# 5. Wyświetlenie obrazu wynikowego
fig, axes = plt.subplots(1, 3, figsize=(15, 5), num="Wyniki")
axes[0].imshow(image)
axes[0].set_title(f"Oryginał {width}x{height}")
axes[1].imshow(gray, cmap="gray")
axes[1].set_title(f"50% + grayscale {gray.shape[1]}x{gray.shape[0]}")
axes[2].imshow(rotated, cmap="gray")
axes[2].set_title(f"Obrót 90° {rotated.shape[1]}x{rotated.shape[0]}")
for ax in axes:
    ax.axis("off")
fig.tight_layout()

# 6. Macierz obrazu w postaci tablicy liczb
print(f"Oryginał: shape={image.shape}, dtype={image.dtype}")
print(f"Wynik:    shape={rotated.shape}, dtype={rotated.dtype}")
print("\nMacierz obrazu wynikowego:")
print(rotated)
# tło jest białe, więc fragment 10x10 bierzemy ze środka obrazu
cy, cx = rotated.shape[0] // 2, rotated.shape[1] // 2
print("\nFragment 10x10 ze środka obrazu:")
print(rotated[cy - 5:cy + 5, cx - 5:cx + 5])

plt.show()
