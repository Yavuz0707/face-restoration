# Yüz restorasyonu

Bu proje, bulanık veya düşük çözünürlüklü portreleri iyileştirmek, sonuçları net referanslarla karşılaştırmak ve tek kişinin göründüğü bir videodan iyileştirilecek tek bir yüz kırpımı seçmek için hazırlanmış bir Windows deneyidir.

- **Restormer** genel amaçlı bir görüntü restorasyon modelidir. Bu projede hareket bulanıklığını azaltan `Motion_Deblurring` ağırlığı kullanılır. [Restormer kaynak deposu](https://github.com/swz30/Restormer)
- **CodeFormer** tespit edip hizaladığı yüzleri öğrenilmiş bir kod kitabıyla iyileştirir. Fotoğraf betiği merkezdeki yüzü seçer, iyileştirilmiş yüzü fotoğrafa geri yerleştirir ve çıktı ölçeğini 1'de tutar. [CodeFormer kaynak deposu](https://github.com/sczhou/CodeFormer)
- **YOLOv8n-face** video karelerinde yüzlerin konumunu sınırlayıcı kutularla belirler. Bu kutular puanlanacak kırpımları oluşturur. [YOLO Face kaynak deposu](https://github.com/akanametov/yolo-face)

## Windows PowerShell kurulumu

Git ve 64 bit Python 3.12 gerekir. Komutları bu deponun kökünde çalıştırın. Model depoları, model ağırlıkları, veri ve çıktılar yerel olarak tutulur.

```powershell
git clone https://github.com/swz30/Restormer.git
git -C .\Restormer checkout --detach 68dc6ac472db26f16361150cb7a96a1bc87da93f
git clone https://github.com/sczhou/CodeFormer.git
git -C .\CodeFormer checkout --detach b33cc7d639d6545bfcccc7e0bc6ae51f24e79c2b

py -3.12 -m venv .\.venv-video
py -3.12 -m venv .\Restormer\.venv
py -3.12 -m venv .\CodeFormer\.venv

$videoPy = '.\.venv-video\Scripts\python.exe'
$restormerPy = '.\Restormer\.venv\Scripts\python.exe'
$codeFormerPy = '.\CodeFormer\.venv\Scripts\python.exe'

foreach ($python in @($videoPy, $restormerPy, $codeFormerPy)) {
    & $python -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
    if ($LASTEXITCODE -ne 0) { throw "PyTorch kurulamadı ($python)" }
}
& $videoPy -m pip install ultralytics==8.4.230 opencv-python scikit-image numpy
& $restormerPy -m pip install einops natsort opencv-python scikit-image tqdm
& $codeFormerPy -m pip install -r .\CodeFormer\requirements.txt
```

Restormer'ın kaynak sürümündeki ağırlık yükleme satırını, ağırlığı seçilen aygıta yükleyecek şekilde güncelleyin. Bu değişiklik CUDA'da kaydedilen ağırlığın CPU ortamında açılmasını sağlar.

```powershell
$demoPath = '.\Restormer\demo.py'
$demo = Get-Content -LiteralPath $demoPath -Raw
$demo.Replace('checkpoint = torch.load(weights)', 'checkpoint = torch.load(weights, map_location=device)') |
    Set-Content -LiteralPath $demoPath -NoNewline -Encoding utf8
```

CodeFormer'ın temiz klonunda BasicSR sürüm dosyasını oluşturun. Bu dosyayı normalde CodeFormer'ın kurulum betiği üretir. Bu çıkarım iş akışı için sürüm bilgilerini yazmak yeterlidir.

```powershell
undefined
```

Resmi sürümlerden ağırlıkları indirin. CodeFormer komutları yüz tespiti ve ayrıştırma ağırlıklarını kendi `weights/facelib/` dizinine, restorasyon ağırlığını `weights/CodeFormer/codeformer.pth` yoluna indirir.

```powershell
Invoke-WebRequest 'https://github.com/swz30/Restormer/releases/download/v1.0/motion_deblurring.pth' -OutFile '.\Restormer\Motion_Deblurring\pretrained_models\motion_deblurring.pth'
Invoke-WebRequest 'https://github.com/akanametov/yolo-face/releases/download/1.0.0/yolov8n-face.pt' -OutFile '.\yolov8n-face.pt'

Push-Location .\CodeFormer
try {
    & .\.venv\Scripts\python.exe .\scripts\download_pretrained_models.py facelib
    & .\.venv\Scripts\python.exe .\scripts\download_pretrained_models.py CodeFormer
} finally {
    Pop-Location
}
```

[Restormer ağırlıkları](https://github.com/swz30/Restormer/releases/tag/v1.0) · [CodeFormer ağırlıkları](https://github.com/sczhou/CodeFormer#download-pre-trained-models) · [YOLOv8n-face ağırlığı](https://github.com/akanametov/yolo-face/releases/tag/1.0.0)

## Fotoğraf iş akışı

Kendi görüntünüzü veya görüntü klasörünüzü `--girdi` ile verin. Aşağıdaki örnek, hareket bulanıklığı uygulanmış portrelerin `hareket` klasöründe olduğunu varsayar. Restormer sonuçları `sonuclarMotion_Deblurring` altında, CodeFormer tam fotoğrafları `sonuclarCodeFormerinal_results` altında oluşturur. CodeFormer ayrıca yüz kırpımlarını kaydeder.

```powershell
py -3.12 -X utf8 .\foto_yuz_onar.py --model restormer --girdi .\hareket --cikti .\sonuclar
py -3.12 -X utf8 .\foto_yuz_onar.py --model codeformer --girdi .\hareket --cikti .\sonuclar\CodeFormer
```

### Görüntü kalitesini ölçme

- **Laplacian varyansı**, gri tonlamalı görüntüdeki hızlı parlaklık değişimlerinin gücünü ölçer. Kenarlar, gürültü ve yapay ayrıntılar puanı yükseltebilir. Puanları aynı boyutta ve aynı bölgeden alınmış görüntüler arasında karşılaştırın.
- **SSIM**, eşleştirilmiş iki görüntü bölgesinin parlaklık, kontrast ve yapı bakımından benzerliğini ölçer. 1 aynı görüntüyü ifade eder. Betikler net referans ile aynı koordinatlardan alınan gri tonlamalı kırpımı karşılaştırır. Deneyde yüz tanıma doğruluğu ölçülmedi.

İlk iki betik özgün deneydeki dosya adlarını bekler. Net JPG'yi `netobama_2012.jpg`, aynı boyuttaki bulanık PNG'yi `hareketobama_2012.png` olarak yerleştirin ve yukarıdaki restorasyonları çalıştırın. `netlik_testi.py` fotoğrafın tamamını ölçer. `yuz_karsilastir.py` açılan pencerede en az 7 × 7 piksel boyutunda yüz bölgesi seçip Enter'a basmanızı ister ve `sonuclaryuz_karsilastirma_ssim.png` dosyasını yazar.

```powershell
& .\.venv-video\Scripts\python.exe -X utf8 .\netlik_testi.py
& .\.venv-video\Scripts\python.exe -X utf8 .\yuz_karsilastir.py
```

Zor koşul deneyi için `net` klasörüne JPG portreler koyun. Hazırlama betiği her portreden düşük çözünürlük (her eksende 1/4 boyuta küçültüp tekrar büyütme), 31 piksellik yatay hareket bulanıklığı ve ikisinin birleşimi olmak üzere üç örnek üretir. Ölçüm betiği her net portrede bir yüz bölgesi seçmenizi ister ve sonuçları `sonuclarzor_karsilastirmaolcumler.csv` ile karşılaştırma panellerine yazar.

```powershell
& .\.venv-video\Scripts\python.exe -X utf8 .\zor_ornekleri_hazirla.py
py -3.12 -X utf8 .\foto_yuz_onar.py --model restormer --girdi .\zor_ornekler --cikti .\sonuclar\zor_restormer
py -3.12 -X utf8 .\foto_yuz_onar.py --model codeformer --girdi .\zor_ornekler --cikti .\sonuclar\zor_codeformer
& .\.venv-video\Scripts\python.exe -X utf8 .\zor_ornekleri_olc.py
```

## Video iş akışı

```powershell
& .\.venv-video\Scripts\python.exe -X utf8 .\video_yuz_testi.py --video .\veri\klip.mp4 --weights .\yolov8n-face.pt --restormer .\Restormer
```

`.eriklip.mp4` yerine tek kişinin göründüğü klibin yolunu verin. Betik 1, 6, 11, … numaralı kareleri inceler. YOLOv8n-face CPU'da 0,50 güven eşiğiyle çalışır. Yüz bulunmayan kareler ve eni veya boyu 32 pikselden küçük yüz kutuları elenir. İncelenen bir karede birden fazla yüz kutusu varsa betik durur.

Her aday kutu, gri tonlamaya çevrilip 128 × 128 piksele ölçeklenerek Laplacian varyansıyla puanlanır. En yüksek puanlı kutunun her kenarına ilgili boyutun %15'i kadar pay eklenir ve kırpım görüntü sınırları içinde tutulur. Restormer bu tek kırpımı `Restormer.venv` ortamında bir kez işler. Çıktı, komutun çalıştırıldığı dizindeki `video_en_iyi_yuz.png` dosyasıdır. Sonraki çalıştırma aynı dosyanın üzerine yazar.

## Doğrulanan deney sonuçları

Tek portre denemesinde tam görüntünün Laplacian varyansı net referansta **449,80**, sentetik hareket bulanıklığı uygulanmış girişte **25,45** ve Restormer çıktısında **77,00** olarak yeniden ölçüldü.

Zor koşul deneyinde üç portre, üç bozulma koşulu ve üç yöntem için saklanan 27 ölçüm, CSV'deki koordinatlar ve yerel görüntüler kullanılarak yeniden hesaplandı. Tablodaki her hücre, ilgili koşuldaki üç yüz bölgesinin ortalama **SSIM / Laplacian varyansı** değeridir.

| Koşul | Bulanık girdi | Restormer | CodeFormer |
| --- | ---: | ---: | ---: |
| Düşük çözünürlük | 0,8249 / 18,81 | 0,8040 / 42,15 | 0,7789 / 420,46 |
| Ağır hareket bulanıklığı | 0,6609 / 28,15 | 0,7800 / 70,42 | 0,6051 / 312,39 |
| Birleşik bozulma | 0,6392 / 5,60 | 0,7013 / 10,89 | 0,5812 / 330,99 |

Restormer, ağır hareket ve birleşik bozulmada ortalama SSIM'i yükseltti. CodeFormer her koşulda en yüksek ortalama Laplacian varyansını verdi. Bu üç portrede daha yüksek kenar tepkisi, ortalamada net referansa daha yüksek yapısal benzerlik getirmedi.

Yerel video denemesi iki kliple tekrarlandı. Özgün klipte **131. kare** (**303,38**), sentetik olarak bulanıklaştırılan klipte **211. kare** (**31,85**) seçildi. Parantez içindeki değerler, iyileştirme öncesi yüz kutusunun Laplacian varyansıdır. Her çalıştırmada üretilen tek yüz PNG'si, ilgili kayıtlı çıktıyla bayt düzeyinde eşleşti.

## İsteğe bağlı CUDA

CPU kurulumu yukarıdaki üç sanal ortamı kullanır. Restormer ve CodeFormer için uygun sürücüsü olan bir NVIDIA GPU'da ayrı bir `.venv-gpu` ortamı oluşturabilirsiniz. Aşağıdaki örnek CUDA 12.8 içindir. [PyTorch kurulum seçenekleri](https://pytorch.org/get-started/locally/)

```powershell
py -3.12 -m venv .\Restormer\.venv-gpu
py -3.12 -m venv .\CodeFormer\.venv-gpu
$restormerGpu = '.\Restormer\.venv-gpu\Scripts\python.exe'
$codeFormerGpu = '.\CodeFormer\.venv-gpu\Scripts\python.exe'
foreach ($python in @($restormerGpu, $codeFormerGpu)) {
    & $python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
    if ($LASTEXITCODE -ne 0) { throw "CUDA PyTorch kurulamadı ($python)" }
    & $python -c "import torch; print(torch.version.cuda, torch.cuda.is_available())"
}
& $restormerGpu -m pip install einops natsort opencv-python scikit-image tqdm
& $codeFormerGpu -m pip install -r .\CodeFormer\requirements.txt

py -3.12 -X utf8 .\foto_yuz_onar.py --model restormer --girdi .\hareket --cikti .\sonuclar\restormer_gpu --ortam .venv-gpu
py -3.12 -X utf8 .\foto_yuz_onar.py --model codeformer --girdi .\hareket --cikti .\sonuclar\codeformer_gpu --ortam .venv-gpu
```

`torch.cuda.is_available()` değerinin `True` olması PyTorch'un CUDA aygıtına erişebildiğini gösterir. Model çıkarımını doğrulamak için gerçek çalıştırma sırasında model parametrelerinin, girdinin ve çıktının aygıtını veya CUDA profil kaydını kontrol edin. Video betiğindeki YOLO tespiti CPU'ya sabittir. Video kırpımını iyileştiren Restormer, `Restormer.venv` ortamındaki PyTorch kurulumuna göre aygıt seçer.

Bu yayına hazırlık sırasında bir portrede hem Restormer hem CodeFormer çıkarımı NVIDIA GeForce RTX 4050 Laptop GPU ile doğrulandı. Her iki modelde ileri geçiş sırasında model parametreleri, girdi ve çıktı `cuda:0` aygıtındaydı. Yukarıdaki görüntü kalitesi tablosu, önceden kaydedilmiş deney görüntülerinden hesaplandı ve CPU ile GPU arasında bir hız karşılaştırması yapılmadı.
