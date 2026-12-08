from pathlib import Path

import cv2

klasor = Path(__file__).resolve().parent

gorseller = {
    "Net": klasor / "net" / "obama_2012.jpg",
    "Hareket bulanıklığı": klasor / "hareket" / "obama_2012.png",
    "Restormer çıktısı": klasor / "sonuclar" / "Motion_Deblurring" / "obama_2012.png",
}

for etiket, dosya in gorseller.items():
    gorsel = cv2.imread(str(dosya), cv2.IMREAD_GRAYSCALE)

    if gorsel is None:
        raise SystemExit(f"Görsel okunamadı: {dosya}")

    puan = cv2.Laplacian(gorsel, cv2.CV_64F).var()
    print(f"{etiket}: {puan:.2f}")