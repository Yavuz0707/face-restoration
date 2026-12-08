"""Windows'ta Restormer veya CodeFormer ile fotoğraf iyileştir."""
import argparse
from pathlib import Path
import subprocess
import sys


MODELLER = {
    "restormer": "Restormer",
    "codeformer": "CodeFormer",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELLER, required=True)
    parser.add_argument("--girdi", type=Path, required=True, help="Görüntü veya klasör")
    parser.add_argument("--cikti", type=Path, default=Path("sonuclar"))
    parser.add_argument("--ortam", default=".venv", help="Model deposundaki sanal ortam")
    args = parser.parse_args()

    kok = Path(__file__).resolve().parent
    repo = kok / MODELLER[args.model]
    python_yolu = "Scripts/python.exe" if sys.platform == "win32" else "bin/python"
    python = repo / args.ortam / python_yolu
    girdi = args.girdi.resolve()
    cikti = args.cikti.resolve()

    if args.model == "restormer":
        betik = repo / "demo.py"
        agirlik = repo / "Motion_Deblurring/pretrained_models/motion_deblurring.pth"
        komut = [
            "--task", "Motion_Deblurring", "--input_dir", str(girdi),
            "--result_dir", str(cikti), "--tile", "256",
        ]
    else:
        betik = repo / "inference_codeformer.py"
        agirlik = repo / "weights/CodeFormer/codeformer.pth"
        komut = [
            "--input_path", str(girdi), "--output_path", str(cikti),
            "--upscale", "1", "--fidelity_weight", "0.5",
            "--only_center_face",
        ]

    if not girdi.is_file() and not girdi.is_dir():
        parser.error(f"Girdi bulunamadı: {girdi}")
    for dosya in (python, betik, agirlik):
        if not dosya.is_file():
            parser.error(f"Dosya bulunamadı: {dosya}")

    sonuc = subprocess.run([str(python), "-X", "utf8", str(betik), *komut], cwd=repo)
    return sonuc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
