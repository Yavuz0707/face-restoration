from pathlib import Path

import cv2
import numpy as np

klasor = Path(__file__).resolve().parent
cikti_klasoru = klasor / "zor_ornekler"
cikti_klasoru.mkdir(exist_ok=True)

hareket_filtresi = np.full((1, 31), 1 / 31, dtype=np.float32)


def dusuk_cozunurluk(gorsel):
    yukseklik, genislik = gorsel.shape[:2]
    kucuk = cv2.resize(
        gorsel, (genislik // 4, yukseklik // 4), interpolation=cv2.INTER_AREA
    )
    return cv2.resize(kucuk, (genislik, yukseklik), interpolation=cv2.INTER_CUBIC)


for dosya in sorted((klasor / "net").glob("*.jpg")):
    net = cv2.imread(str(dosya))
    if net is None:
        raise SystemExit(f"Görsel okunamadı: {dosya}")

    agir_hareket = cv2.filter2D(net, -1, hareket_filtresi)
    ornekler = {
        "dusuk_cozunurluk": dusuk_cozunurluk(net),
        "agir_hareket": agir_hareket,
        "birlesik": dusuk_cozunurluk(agir_hareket),
    }

    for kosul, gorsel in ornekler.items():
        cikti = cikti_klasoru / f"{dosya.stem}__{kosul}.png"
        if not cv2.imwrite(str(cikti), gorsel):
            raise SystemExit(f"Görsel kaydedilemedi: {cikti}")
        print(cikti.name)