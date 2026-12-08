import csv
from pathlib import Path

import cv2
from skimage.metrics import structural_similarity

kok = Path(__file__).resolve().parent
sonuclar = kok / "sonuclar"
cikti_klasoru = sonuclar / "zor_karsilastirma"
cikti_klasoru.mkdir(exist_ok=True)

kosullar = ("dusuk_cozunurluk", "agir_hareket", "birlesik")
satirlar = []


def gorseli_oku(dosya):
    gorsel = cv2.imread(str(dosya))
    if gorsel is None:
        raise SystemExit(f"Görsel okunamadı: {dosya}")
    return gorsel


def griye_cevir(gorsel):
    return cv2.cvtColor(gorsel, cv2.COLOR_BGR2GRAY)


for net_dosya in sorted((kok / "net").glob("*.jpg")):
    net = gorseli_oku(net_dosya)
    pencere = f"{net_dosya.stem} - Yuzu sec ve Enter'a bas"
    cv2.namedWindow(pencere, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(pencere, 540, 720)
    x, y, genislik, yukseklik = cv2.selectROI(
        pencere, net, showCrosshair=False
    )
    cv2.destroyAllWindows()

    if genislik < 7 or yukseklik < 7:
        raise SystemExit(f"Geçerli bir yüz bölgesi seçilmedi: {net_dosya.name}")

    yuz_bolgesi = (
        slice(y, y + yukseklik),
        slice(x, x + genislik),
    )
    net_yuz = net[yuz_bolgesi]
    net_gri = griye_cevir(net_yuz)

    for kosul in kosullar:
        ad = f"{net_dosya.stem}__{kosul}.png"
        dosyalar = {
            "Bulanik girdi": kok / "zor_ornekler" / ad,
            "Restormer": sonuclar / "zor_restormer" / "Motion_Deblurring" / ad,
            "CodeFormer": sonuclar / "zor_codeformer" / "final_results" / ad,
        }

        paneller = [("Net orijinal", net_yuz)]
        print(f"\n{net_dosya.stem} | {kosul}")

        for yontem, dosya in dosyalar.items():
            gorsel = gorseli_oku(dosya)
            if gorsel.shape != net.shape:
                raise SystemExit(f"Görsel boyutu net orijinalle farklı: {dosya}")

            yuz = gorsel[yuz_bolgesi]
            gri = griye_cevir(yuz)
            ssim = structural_similarity(net_gri, gri, data_range=255)
            laplacian = cv2.Laplacian(gri, cv2.CV_64F).var()

            print(f"  {yontem:<14} SSIM: {ssim:.4f}  Laplacian: {laplacian:.2f}")
            satirlar.append([
                net_dosya.stem, kosul, yontem, f"{ssim:.4f}",
                f"{laplacian:.2f}", x, y, genislik, yukseklik,
            ])
            paneller.append((yontem, yuz))

        etiketli_paneller = []
        for etiket, yuz in paneller:
            panel = cv2.copyMakeBorder(
                yuz, 32, 0, 0, 0, cv2.BORDER_CONSTANT, value=(24, 24, 24)
            )
            cv2.putText(
                panel, etiket, (6, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 255, 255), 1, cv2.LINE_AA,
            )
            etiketli_paneller.append(panel)

        cikti = cikti_klasoru / ad
        if not cv2.imwrite(str(cikti), cv2.hconcat(etiketli_paneller)):
            raise SystemExit(f"Karşılaştırma kaydedilemedi: {cikti}")

csv_dosyasi = cikti_klasoru / "olcumler.csv"
with csv_dosyasi.open("w", newline="", encoding="utf-8-sig") as dosya:
    yazici = csv.writer(dosya, delimiter=";")
    yazici.writerow([
        "Portre", "Kosul", "Yontem", "SSIM", "Laplacian",
        "Yuz_X", "Yuz_Y", "Yuz_Genislik", "Yuz_Yukseklik",
    ])
    yazici.writerows(satirlar)

print(f"\n{len(satirlar)} ölçüm kaydedildi: {csv_dosyasi}")