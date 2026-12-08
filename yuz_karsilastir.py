from pathlib import Path

import cv2
from skimage.metrics import structural_similarity

klasor = Path(__file__).resolve().parent
sonuc_klasoru = klasor / "sonuclar"

dosyalar = {
    "Net orijinal": klasor / "net" / "obama_2012.jpg",
    "Bulanik": klasor / "hareket" / "obama_2012.png",
    "Restormer": sonuc_klasoru / "Motion_Deblurring" / "obama_2012.png",
    "CodeFormer": sonuc_klasoru / "CodeFormer" / "final_results" / "obama_2012.png",
}

gorseller = {}

for etiket, dosya in dosyalar.items():
    gorsel = cv2.imread(str(dosya))

    if gorsel is None:
        raise SystemExit(f"Görsel okunamadı: {dosya}")

    gorseller[etiket] = gorsel

net = gorseller["Net orijinal"]

for etiket, gorsel in gorseller.items():
    if gorsel.shape != net.shape:
        raise SystemExit(f"{etiket} görselinin boyutu net orijinalle aynı olmalı.")

pencere = "Yuzu sec ve Enter'a bas"
cv2.namedWindow(pencere, cv2.WINDOW_NORMAL)
cv2.resizeWindow(pencere, 540, 720)

x, y, genislik, yukseklik = cv2.selectROI(
    pencere, net, showCrosshair=False
)
cv2.destroyAllWindows()

if genislik < 7 or yukseklik < 7:
    raise SystemExit("SSIM için en az 7 × 7 piksellik bir bölge seçmelisin.")

net_yuz = net[y:y + yukseklik, x:x + genislik]
net_gri = cv2.cvtColor(net_yuz, cv2.COLOR_BGR2GRAY)

paneller = []

for etiket, gorsel in gorseller.items():
    yuz = gorsel[y:y + yukseklik, x:x + genislik]
    gri = cv2.cvtColor(yuz, cv2.COLOR_BGR2GRAY)

    laplacian = cv2.Laplacian(gri, cv2.CV_64F).var()
    ssim = structural_similarity(net_gri, gri, data_range=255)

    print(f"{etiket:<13} | Laplacian: {laplacian:7.2f} | SSIM: {ssim:.4f}")

    panel = cv2.copyMakeBorder(
        yuz, 36, 0, 0, 0, cv2.BORDER_CONSTANT, value=(24, 24, 24)
    )
    cv2.putText(
        panel, etiket, (8, 25), cv2.FONT_HERSHEY_SIMPLEX,
        0.65, (255, 255, 255), 1, cv2.LINE_AA
    )
    paneller.append(panel)

cikti = sonuc_klasoru / "yuz_karsilastirma_ssim.png"

if not cv2.imwrite(str(cikti), cv2.hconcat(paneller)):
    raise SystemExit(f"Karşılaştırma kaydedilemedi: {cikti}")

print(f"\nKarşılaştırma kaydedildi: {cikti}")