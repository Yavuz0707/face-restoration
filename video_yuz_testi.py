"""Tek kişinin göründüğü klipten bir yüz seç ve bir kez iyileştir."""
import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import cv2
from ultralytics import YOLO


def en_iyi_yuzu_sec(video, model):
    kamera = cv2.VideoCapture(str(video))
    if not kamera.isOpened():
        raise SystemExit(f"Video açılamadı: {video}")

    en_iyi = None
    en_iyi_puan = -1.0
    secilen_kare = 0
    kare_no = 0

    try:
        while True:
            ok, kare = kamera.read()
            if not ok:
                break
            kare_no += 1
            # Demo için her beşinci kareyi değerlendir.
            if (kare_no - 1) % 5:
                continue

            sonuc = model.predict(kare, conf=0.5, device="cpu", verbose=False)[0]
            if not len(sonuc.boxes):
                continue
            if len(sonuc.boxes) > 1:
                raise SystemExit("Bu demo tek kişinin göründüğü klipler içindir.")

            x1, y1, x2, y2 = map(int, sonuc.boxes.xyxy[0].tolist())
            h, w = kare.shape[:2]
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            genislik, yukseklik = x2 - x1, y2 - y1
            if min(genislik, yukseklik) < 32:
                continue
            yuz = kare[y1:y2, x1:x2]
            gri = cv2.cvtColor(yuz, cv2.COLOR_BGR2GRAY)
            gri = cv2.resize(gri, (128, 128), interpolation=cv2.INTER_AREA)
            puan = cv2.Laplacian(gri, cv2.CV_64F).var()
            if puan > en_iyi_puan:
                en_iyi_puan = puan
                secilen_kare = kare_no
                dx, dy = round(genislik * 0.15), round(yukseklik * 0.15)
                en_iyi = kare[max(0, y1-dy):min(h, y2+dy),
                              max(0, x1-dx):min(w, x2+dx)].copy()
    finally:
        kamera.release()

    if en_iyi is None:
        raise SystemExit("Videoda yeterli büyüklükte bir yüz bulunamadı.")
    return en_iyi, secilen_kare, en_iyi_puan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--restormer", type=Path, required=True)
    args = parser.parse_args()

    repo = args.restormer.resolve()
    python = repo / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    model_agirligi = repo / "Motion_Deblurring/pretrained_models/motion_deblurring.pth"
    for dosya in (args.video, args.weights, python, repo / "demo.py", model_agirligi):
        if not dosya.is_file():
            raise SystemExit(f"Dosya bulunamadı: {dosya}")

    yuz, kare_no, puan = en_iyi_yuzu_sec(args.video, YOLO(str(args.weights)))
    print(f"Seçilen kare: {kare_no} | Laplacian: {puan:.2f}", flush=True)
    with TemporaryDirectory() as klasor:
        gecici = Path(klasor)
        girdi = gecici / "secilen_yuz.png"
        if not cv2.imwrite(str(girdi), yuz):
            raise SystemExit("Seçilen yüz geçici klasöre yazılamadı.")
        subprocess.run([
            str(python), str(repo / "demo.py"), "--task", "Motion_Deblurring",
            "--input_dir", str(girdi), "--result_dir", str(gecici),
            "--tile", "256",
        ], cwd=repo, check=True)
        iyilestirilmis = cv2.imread(str(gecici / "Motion_Deblurring" / girdi.name))
        if iyilestirilmis is None:
            raise SystemExit("Restormer çıktısı okunamadı.")
        cikti = Path("video_en_iyi_yuz.png").resolve()
        if not cv2.imwrite(str(cikti), iyilestirilmis):
            raise SystemExit(f"Sonuç yazılamadı: {cikti}")
    print(f"Tek sonuç: {cikti}")


if __name__ == "__main__":
    main()
