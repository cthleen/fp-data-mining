# S4: Multi-task learning & XAI

Pemilik: Steven. Notebook: [`notebooks/s4_multitask_xai.ipynb`](../../notebooks/s4_multitask_xai.ipynb).

S4 menjawab dua pertanyaan. Pertama, apakah cara menyusun label (flat, hierarchical, multi-task, conditional) mengubah hasil, terutama di foto lapangan. Kedua, bagian gambar mana yang dipakai model untuk menebak, dan apakah itu daunnya.

> **Status (10 Desember 2026).** Semua angka di bawah berasal dari **seed 42** (48 run deep learning, 48 run machine learning). Training seed 1 dan 2 dihentikan. Dari seed 1 hanya 8 run deep learning yang selesai (EfficientNet-B0 dan ConvNeXt-Tiny, `no_preprocessing`), dan run itu tidak dipakai di tabel ini.

## Hasil singkat

1. **Multi-task menaikkan skor foto lapangan.** Deep learning: macro-F1 PlantDoc test naik 0,036 dibanding flat (rentang 95%: 0,026 sampai 0,045), lebih baik di 12 dari 12 pasangan. Di PlantVillage selisihnya di bawah 0,002.
2. **Conditional juga naik, hierarchical tidak.** Conditional +0,022 (0,012 sampai 0,031). Hierarchical +0,003, tidak nyata.
3. **Resep S1 lebih berpengaruh daripada struktur.** Ganti latar + FDA menaikkan macro-F1 PlantDoc test 0,08 sampai 0,15 untuk ketiga backbone, dengan biaya PlantVillage turun 0,003 sampai 0,014.
4. **Tanpa resep S1, model menganggap foto lapangan sebagai latar.** EfficientNet-B0 tanpa preprocessing menebak `Background_without_leaves` pada 63% foto PlantDoc. Dengan resep S1 angkanya 5 sampai 14%.
5. **XAI membuktikan hipotesis S1: tanpa resep S1, model bergantung pada latar studio.** Daun PlantVillage yang sama ditempel ke latar lain. Model deep learning tanpa preprocessing lalu menebak 61 sampai 85% daun itu sebagai latar tanpa daun, akurasinya jatuh ke 12 sampai 38%, dan peta Grad-CAM-nya pindah ke latar. Dengan resep S1, peta tetap di daun dan akurasinya 97 sampai 99%. Lihat [temuan XAI nomor 1](#temuan).
6. **Model terbaik:** ConvNeXt-Tiny + `background_fda` + conditional, macro-F1 PlantDoc test 0,420 (dipilih dari PlantDoc dev).

## Desain

| Faktor | Isi |
|---|---|
| Struktur | flat, hierarchical, multi-task, conditional (tabel di bawah) |
| Kondisi data | `no_preprocessing` (kontrol) dan tiga resep terbaik S1: `background_fda_ema`, `multi_leaf_background_fda`, `background_fda` |
| Deep learning | EfficientNet-B0, MobileNetV3-Large, ConvNeXt-Tiny (tiga terbaik S3) |
| Machine learning | fitur beku MobileNetV3-Large + logistic regression, SVM RBF, random forest (tiga terbaik S2) |
| Seed | 42 (seed 1 dan 2 direncanakan, lalu dihentikan) |
| Total | (3 backbone + 3 classifier) x 4 kondisi x 4 struktur = 96 run per seed |

| Struktur | Cara kerja | Probabilitas 39 kelas |
|---|---|---|
| Flat | Satu keluaran 39 kelas | softmax |
| Hierarchical | Tebak tanaman, lalu kelas di dalam tanaman itu | p(tanaman) x p(kelas \| tanaman) |
| Multi-task | Dua head terpisah: tanaman dan penyakit | p(tanaman) x p(penyakit), dinormalkan ke 39 pasangan |
| Conditional | Head penyakit diberi tahu tanamannya | p(tanaman) x p(penyakit \| tanaman) |

Keempat struktur dilatih dari batch yang sama, jadi selisih antarstruktur adalah perbandingan berpasangan. Semua model dilatih ulang di satu mesin (RTX 6000 Ada, 48 GB) dengan pengaturan S1: AdamW lr 3e-4, weight decay 0,05, batch 64, label smoothing 0,1.

**Evaluasi.** PlantVillage test memakai split per daun. PlantDoc dipakai sebagai uji luar: folder train jadi **dev** (untuk memilih model), folder test jadi **test** (hanya dilaporkan). Prediksi PlantDoc memakai TTA 8 tampilan dan dibatasi ke 28 kelas yang ada di PlantDoc (lihat [Strict lawan restricted](#strict-lawan-restricted)).

## Hasil

### Struktur klasifikasi

Selisih macro-F1 terhadap flat, berpasangan pada model dan kondisi data (12 pasangan). Rentang = interval kepercayaan 95% dari bootstrap. Tebal = rentang tidak melewati nol. Di PlantVillage selisih deep learning nyata tetapi sangat kecil.

| Struktur | DL, PlantVillage test | DL, PlantDoc test | ML, PlantVillage test | ML, PlantDoc test |
|---|---|---|---|---|
| Hierarchical | **-0,001** | +0,003 | -0,004 | **+0,023** (0,015 sampai 0,031) |
| Multi-task | **-0,001** | **+0,036** (0,026 sampai 0,045) | **-0,101** | +0,005 |
| Conditional | 0,000 | **+0,022** (0,012 sampai 0,031) | **-0,064** | **+0,034** (0,013 sampai 0,055) |

![Selisih macro-F1 tiap struktur terhadap flat](figures/structure_vs_flat.png)

Catatan:
- Kenaikan deep learning datang dari dua sisi: kesalahan "tanaman salah" turun dari 35,2% (flat) ke 32,7% (multi-task), dan akurasi penyakit naik dari 61,4% ke 63,6%.
- Untuk machine learning, hasil dev dan test tidak searah (misalnya conditional: dev -0,012, test +0,034). Dengan satu seed, kesimpulan ML ini lemah.
- Penurunan besar ML di PlantVillage berasal dari random forest. Multi-task random forest turun dari 0,86 ke 0,77 tanpa preprocessing, dan ke 0,32 sampai 0,40 dengan resep S1.

### Preprocessing S1

Selisih macro-F1 PlantDoc test terhadap `no_preprocessing`, berpasangan pada struktur (4 pasangan).

| Model | `background_fda_ema` | `multi_leaf_background_fda` | `background_fda` |
|---|---|---|---|
| EfficientNet-B0 | +0,146 | +0,111 | +0,135 |
| MobileNetV3-Large | +0,119 | +0,127 | +0,108 |
| ConvNeXt-Tiny | +0,093 | +0,077 | +0,094 |
| SVM RBF | +0,226 | +0,187 | +0,208 |
| Logistic regression | +0,037 | +0,008 | +0,059 |
| Random forest | -0,002 | -0,022 | -0,014 |

Resep S1 membantu semua backbone deep learning dan SVM. Random forest tidak terbantu. Di PlantVillage test semua model turun sedikit (DL 0,003 sampai 0,014, ML 0,09 sampai 0,32).

### Strict lawan restricted

PlantDoc hanya punya 28 dari 39 kelas. Kelas `Background_without_leaves` dan 10 kelas penyakit lain tidak ada di sana. Skor utama memakai prediksi **restricted**: peluang dibatasi ke 28 kelas itu, lalu diambil yang tertinggi. Prediksi **strict** memilih dari semua 39 kelas. Istilah dan cara lapor mengikuti Ho-Lam dan Nguyen (2026).

Semua foto PlantDoc (2.578), TTA 8 tampilan, rata-rata 4 struktur.

| Model | Kondisi | Akurasi strict | Akurasi restricted | Strict = latar |
|---|---|---|---|---|
| EfficientNet-B0 | `no_preprocessing` | 13,0% | 27,9% | 63,4% |
| EfficientNet-B0 | `background_fda_ema` | 36,9% | 43,8% | 13,8% |
| MobileNetV3-Large | `no_preprocessing` | 14,3% | 29,9% | 60,3% |
| MobileNetV3-Large | `background_fda_ema` | 35,7% | 41,7% | 10,8% |
| ConvNeXt-Tiny | `no_preprocessing` | 23,2% | 35,5% | 38,0% |
| ConvNeXt-Tiny | `background_fda_ema` | 42,1% | 46,9% | 5,2% |
| SVM RBF | `no_preprocessing` | 3,2% | 11,1% | 79,2% |
| SVM RBF | `background_fda_ema` | 23,2% | 27,2% | 3,0% |

Tanpa resep S1, sebagian besar foto lapangan ditebak sebagai latar. Skor restricted model itu sebagian besar berasal dari pilihan kedua. Tabel lengkap ada di [`summary/plantdoc_strict_vs_restricted.csv`](summary/plantdoc_strict_vs_restricted.csv).

### Model terbaik dan kelas yang gagal

Dipilih dari macro-F1 PlantDoc dev, dilaporkan di PlantDoc test.

| Jalur | Model | PlantDoc dev | PlantDoc test |
|---|---|---|---|
| Deep learning | ConvNeXt-Tiny + `background_fda` + conditional | 0,418 | 0,420 |
| Machine learning | SVM RBF + `background_fda_ema` + hierarchical | 0,238 | 0,313 |

Recall terendah pada model deep learning terbaik: Tomato Spider mites 0,00, Tomato Bacterial spot 0,02, Tomato mosaic virus 0,07, Tomato healthy 0,11, Peach healthy 0,12. Kesalahan terbanyak terjadi di dalam tanaman yang sama, misalnya Bacterial spot ke Septoria leaf spot (tomat) dan Northern Leaf Blight ke Cercospora (jagung).

## XAI

Untuk setiap model seed 42 dan setiap label diambil hingga 3 gambar yang ditebak benar dan 3 yang ditebak salah, di PlantVillage test dan PlantDoc. Peta dibuat untuk kelas prediksi.

| Jalur | Metode | Cara kerja singkat |
|---|---|---|
| Deep learning | Grad-CAM | Bobot tiap feature map = rata-rata gradien skor kelas |
| Deep learning | Grad-CAM++ | Seperti Grad-CAM, hanya gradien positif, ditimbang per lokasi |
| Deep learning | Score-CAM | Tanpa gradien. Bobot = peluang kelas saat gambar ditutup dengan tiap feature map |
| Machine learning | Occlusion | Petak 32 x 32 ditutup bergantian, peta = turunnya peluang kelas |

Ukuran yang dipakai:
- **Perhatian ke daun**: bagian peta di dalam masker daun (PlantVillage, latar polos).
- **Perhatian ke daun di latar baru**: daun yang sama ditempel ke foto latar lain, lalu diukur lagi. Model yang bergantung pada latar akan berpindah melihat ke luar daun.
- **Deletion AUC** (lebih rendah lebih baik) dan **insertion AUC** (lebih tinggi lebih baik): seberapa cepat keyakinan model turun atau naik saat piksel terpenting menurut peta dihapus atau dimunculkan.

### Temuan

**1. Bukti hipotesis S1: tanpa resep S1, model bergantung pada latar studio, bukan pada daun.**

S1 menyimpulkan bahwa masalah utama di foto lapangan adalah latar studio, lalu menitipkan hipotesis ke S4 bahwa model baseline banyak melihat latar ([README S1](../s1/README.md), bagian Catatan untuk skenario lain). Skor PlantDoc saja belum membuktikan hal itu, karena foto lapangan juga berbeda dalam cahaya, sudut, ukuran daun, dan jumlah daun. S4 mengujinya dengan intervensi: daunnya tetap sama, hanya latarnya yang diganti.

Cara uji:
- Ambil gambar PlantVillage test yang ditebak benar di latar aslinya, sekitar 105 sampai 112 gambar per model dari 39 kelas.
- Pisahkan daun dengan masker, perkecil ke 70% bingkai, lalu tempel di tengah foto kelas `Background_without_leaves` dari split val. Foto latar ini tidak pernah dipakai saat latihan. Resep S1 juga hanya mengambil latar dari split train.
- Tebak ulang dan buat peta lagi. Grad-CAM untuk deep learning, occlusion untuk machine learning.

Hasil (rata-rata semua struktur yang punya peta. "Resep S1" adalah rata-rata ketiga resep. Akurasi di latar asli 100% karena hanya gambar yang benar yang diambil):

| Model | Kondisi | Perhatian ke daun, latar asli | Perhatian ke daun, latar baru | Akurasi di latar baru | Ditebak latar tanpa daun |
|---|---|---|---|---|---|
| EfficientNet-B0 | `no_preprocessing` | 0,73 | 0,28 | 12,0% | **84,7%** |
| EfficientNet-B0 | resep S1 | 0,71 | 0,62 | 96,9% | 2,1% |
| MobileNetV3-Large | `no_preprocessing` | 0,71 | 0,25 | 16,0% | **80,3%** |
| MobileNetV3-Large | resep S1 | 0,74 | 0,69 | 96,9% | 2,3% |
| ConvNeXt-Tiny | `no_preprocessing` | 0,59 | 0,32 | 38,4% | **60,7%** |
| ConvNeXt-Tiny | resep S1 | 0,78 | 0,78 | 98,6% | 1,7% |
| Logistic regression | `no_preprocessing` | 0,54 | 0,30 | 21,0% | **56,3%** |
| Logistic regression | resep S1 | 0,60 | 0,41 | 50,0% | 1,7% |
| SVM RBF | `no_preprocessing` | 0,56 | 0,23 | 6,0% | **78,2%** |
| SVM RBF | resep S1 | 0,62 | 0,45 | 59,3% | 2,7% |
| Random forest | `no_preprocessing` | 0,54 | 0,23 | 7,9% | **77,8%** |
| Random forest | resep S1 | 0,53 | 0,34 | 30,0% | 7,5% |

![Uji ganti latar, EfficientNet-B0 flat, Grad-CAM](figures/background_swap_efficientnet_b0_flat.png)

Contoh di atas dipilih acak dari gambar yang ditebak benar oleh kedua model di latar asli, bukan dipilih manual. Di latar asli kedua model sama-sama melihat daun. Di latar baru, model tanpa preprocessing memindahkan peta ke latar dan menebak latar tanpa daun pada 5 dari 6 daun. Model dengan resep S1 tetap menyorot daun dan benar pada 5 dari 6 daun. Satu daun apel sehat tetap benar tanpa preprocessing, dan satu daun apel sehat lain ditebak Cherry healthy oleh model resep S1. Jadi contoh ini mengikuti angka di tabel dan tidak hanya menampilkan kasus yang cocok.

Cara membaca:
- Daunnya sama persis dan tetap terlihat utuh. Model deep learning dengan resep S1 masih benar pada 97 sampai 99% gambar, jadi daun itu sendiri cukup untuk menebak.
- Model tanpa preprocessing kehilangan sebagian besar tebakannya, dan kesalahannya bukan tertukar ke penyakit lain. Sebagian besar daun ditebak "latar tanpa daun" (61 sampai 85% untuk deep learning, 56 sampai 78% untuk machine learning). Artinya model belajar mengenali "ada daun" dari latar studio yang polos. Latar yang bukan studio dianggap tanda tidak ada daun, walaupun daunnya jelas ada di tengah gambar.
- Petanya ikut berpindah. Perhatian ke daun model deep learning tanpa preprocessing turun dari sekitar 0,6 sampai 0,7 ke sekitar 0,3, jadi sebagian besar peta jatuh di latar. Dengan resep S1 perhatian ke daun hampir tidak berubah.
- Di latar studio aslinya, peta model tanpa preprocessing sudah jatuh di daun (0,71 sampai 0,73 untuk EfficientNet-B0 dan MobileNetV3). Jadi Grad-CAM pada gambar PlantVillage biasa tidak cukup untuk melihat masalah ini. Ketergantungan pada latar baru terlihat setelah latarnya diganti.

Bukti pendukung di foto lapangan, yang diminta S1:
- Prediksi strict di PlantDoc mengikuti pola yang sama. Tanpa preprocessing, 38 sampai 63% foto ditebak latar tanpa daun oleh model deep learning dan 79% oleh SVM. Dengan `background_fda_ema` angkanya 3 sampai 14% (tabel [Strict lawan restricted](#strict-lawan-restricted)).
- Pada [gambar empat kondisi data](#gambar), model tanpa preprocessing menyorot latar pada Tomato Leaf Mold dan Apple scab, sedangkan ketiga resep S1 menyorot bercak di daun.
- PlantDoc tidak punya masker daun, jadi perhatian ke daun di foto lapangan tidak bisa diukur langsung. Uji ganti latar dipakai sebagai pengganti yang terkontrol.

Batasan:
- Satu seed (42).
- Latar uji berasal dari jenis foto yang sama dengan latar pengganti saat latihan resep S1 (kelas `Background_without_leaves`, beda split). Ini menguntungkan resep S1, jadi angka 97 sampai 99% sebaiknya dibaca sebagai batas atas. Bukti PlantDoc, yang tidak dipakai saat latihan, tetap menunjukkan arah yang sama.
- Machine learning hanya terbantu sebagian (akurasi 30 sampai 59%). Fiturnya berasal dari MobileNetV3-Large beku, jadi resep S1 hanya mengubah data latih classifier, bukan fiturnya.

Tabel per run ada di [`summary/xai_background_swap_runs.csv`](summary/xai_background_swap_runs.csv), ringkasannya di [`summary/xai_background_swap.csv`](summary/xai_background_swap.csv).

**2. Grad-CAM paling sesuai dengan perilaku model.** Rata-rata semua model deep learning, tebakan benar:

| Metode | Deletion AUC | Insertion AUC |
|---|---|---|
| Grad-CAM | **0,227** | **0,603** |
| Grad-CAM++ | 0,236 | 0,577 |
| Score-CAM | 0,266 | 0,560 |

Untuk tebakan salah, insertion AUC ketiga metode turun ke 0,32 sampai 0,38, karena keyakinan model pada kelas yang salah memang rendah.

**3. Peta kosong.** Sebagian peta bernilai nol di semua piksel, jadi di gambar tidak ada warna sama sekali. Ini tidak berarti model menebak tanpa melihat apa pun. Artinya, menurut cara hitung metode itu, tidak ada lokasi yang menaikkan skor kelas yang sedang dijelaskan.

Persentase peta kosong per model dan metode (semua struktur dan kondisi data digabung):

| Model | Metode | PlantDoc benar | PlantDoc salah | PlantVillage benar | PlantVillage salah |
|---|---|---|---|---|---|
| ConvNeXt-Tiny | Grad-CAM | 0% | 0% | 0% | 0% |
| ConvNeXt-Tiny | Grad-CAM++ | 1,1% | 0,9% | **11,5%** | 1,6% |
| ConvNeXt-Tiny | Score-CAM | 1,0% | 0,1% | **11,2%** | 1,6% |
| EfficientNet-B0 | Grad-CAM | 4,9% | **17,2%** | 0% | 0% |
| EfficientNet-B0 | Grad-CAM++ | 4,7% | **17,2%** | 0% | 0% |
| EfficientNet-B0 | Score-CAM | 0,1% | 0,8% | 1,3% | 2,2% |
| MobileNetV3-Large | Grad-CAM | 1,5% | 2,4% | 0% | 0% |
| MobileNetV3-Large | Grad-CAM++ | 0% | 0% | 0% | 0% |
| MobileNetV3-Large | Score-CAM | 0% | 0,1% | 0,8% | 0,3% |
| LR, RF, SVM | Occlusion | 0% | 0 sampai 0,1% | 0 sampai 0,3% | 0 sampai 0,2% |

Ada tiga penyebab, dan dua kelompok angka tebal di atas masing-masing punya penyebab utama yang berbeda.

*a. Di PlantDoc, prediksi restricted sering berbeda dari prediksi strict (EfficientNet-B0, tebakan salah).* Peta PlantDoc dibuat untuk prediksi restricted, yaitu kelas tertinggi di antara 28 kelas PlantDoc. Prediksi strict atas 39 kelas bisa berada di luar 28 kelas itu, paling sering latar tanpa daun. Pada satu tampilan gambar, prediksi strict EfficientNet-B0 `no_preprocessing` flat jatuh di luar 28 kelas pada 70,6% foto PlantDoc. Pada 63,5% foto, prediksi strict-nya latar tanpa daun. Semua peta kosong model ini di PlantDoc punya prediksi strict di luar 28 kelas, dengan peluang rata-rata 0,83 untuk prediksi strict dan hanya 0,016 untuk kelas yang dijelaskan. Skor yang diturunkan adalah log-peluang kelas, dan untuk kelas berpeluang kecil gradiennya pada dasarnya mengukur seberapa jauh kelas itu kalah dari prediksi strict. Di foto seperti ini, setiap bagian gambar lebih mendukung "latar" daripada penyakit yang dijelaskan, sehingga Grad-CAM dan Grad-CAM++ tidak menemukan lokasi yang berkontribusi positif. Karena itu peta kosong hampir tidak ada di PlantVillage, tempat semua 39 kelas boleh dipilih. Pada ConvNeXt-Tiny `background_fda_ema` conditional, yang prediksi strict-nya jatuh di luar 28 kelas hanya pada 20,8% foto PlantDoc, peta kosong di PlantDoc jauh lebih jarang.

*b. Lapisan yang dibaca punya aktivasi negatif (ConvNeXt-Tiny, tebakan benar di PlantVillage).* Ketiga metode CAM berasumsi feature map bernilai nol atau positif, seperti keluaran ReLU pada VGG dan ResNet di makalah aslinya. Peta ConvNeXt-Tiny diambil dari keluaran stage terakhir, yaitu hasil penjumlahan residual tanpa fungsi aktivasi. Sekitar separuh nilainya negatif. Peta EfficientNet-B0 diambil dari blok terakhir yang berupa linear bottleneck, jadi bisa negatif juga. Grad-CAM++ hanya memakai gradien positif, dan Score-CAM memberi bobot yang selalu positif. Bila channel berbobot besar bernilai negatif di hampir semua lokasi, jumlah tertimbangnya negatif di mana-mana, lalu ReLU di akhir metode mengubahnya menjadi nol. Itu sebabnya sekitar 11% tebakan benar ConvNeXt di PlantVillage tetap punya peta Grad-CAM++ dan Score-CAM kosong, walaupun daunnya jelas dan peluang prediksinya rata-rata sekitar 0,87. Grad-CAM pada model yang sama tidak pernah kosong karena bobotnya boleh negatif, sehingga channel negatif dengan bobot negatif tetap menyumbang nilai positif.

*c. Gradien log-peluang mengecil saat model sangat yakin.* Grad-CAM didefinisikan pada skor kelas sebelum softmax (Selvaraju dkk., 2017). Peta di sini diturunkan dari log-peluang. Turunan log-peluang terhadap skor kelasnya sendiri adalah 1 dikurangi peluangnya, jadi mendekati nol bila peluangnya mendekati 1 (Lerma dan Lucas, 2023). Peta tebakan yang sangat yakin menjadi lemah dan lebih mudah jatuh ke nol bila digabung dengan penyebab b.

Cara memperlakukan peta kosong:
- Di gambar per tanaman, peta kosong tetap ditampilkan dengan tulisan "peta kosong". Keterangannya menyebut prediksi strict bila berbeda dari prediksi restricted (penyebab a). Bila sama, ditulis "tanpa kontribusi positif" (penyebab b dan c).
- Peta kosong tidak ikut dirata-ratakan pada perhatian ke daun, deletion AUC, dan insertion AUC di atas. Persentase lengkapnya ada di [`summary/xai_empty_maps.csv`](summary/xai_empty_maps.csv).
- Di PlantDoc, peta kosong tetap informatif. Peta itu menandai foto yang oleh model dianggap latar, sehingga tebakan restricted-nya hanya pilihan kedua. Ini sejalan dengan tabel strict lawan restricted.

**4. Head tanaman dan head penyakit melihat bagian yang mirip.** Korelasi peta kedua head di PlantDoc: multi-task 0,55 sampai 0,57, hierarchical 0,42 sampai 0,51, conditional 0,39 sampai 0,42. Pada tebakan benar korelasinya lebih tinggi daripada tebakan salah (multi-task 0,61 lawan 0,51).

### Gambar

**Tiga metode pada gambar yang sama** (ConvNeXt-Tiny, `background_fda_ema`, conditional, PlantDoc). Pada Grape dan Peach healthy ketiga peta jatuh di daun. Pada Cherry yang salah ditebak, ketiganya menyorot daun di tepi kiri dan mengabaikan buah ceri. Grad-CAM++ cenderung lebih lebar dibanding Grad-CAM.

![Grad-CAM, Grad-CAM++, dan Score-CAM pada gambar yang sama](figures/cam_methods_convnext_tiny-background_fda_ema-conditional-seed42.png)

**Gambar yang sama, empat kondisi data** (EfficientNet-B0, flat, Grad-CAM, PlantDoc). Pada Tomato Leaf Mold, model tanpa preprocessing menyorot area luas termasuk latar dan salah tebak, sedangkan ketiga resep S1 fokus ke bercak dan benar. Pada Apple scab, model tanpa preprocessing menyorot sudut latar.

![Grad-CAM untuk empat kondisi data](figures/panel_conditions_efficientnet_b0_flat.png)

**Peta per head** (EfficientNet-B0, `background_fda_ema`, multi-task). Pada sebagian besar gambar kedua head melihat daun yang sama. Pada Raspberry yang salah ditebak, head penyakit melihat bagian lain dari head tanaman.

![Peta head tanaman dan head penyakit](figures/head_maps_efficientnet_b0-background_fda_ema-multi_task-seed42.png)

**Benar lawan salah per tanaman** (EfficientNet-B0, `no_preprocessing`, flat, PlantDoc jagung). Empat dari sembilan tebakan "benar" punya peluang di bawah 0,05, dengan prediksi strict latar tanpa daun atau Corn healthy. Peta Grad-CAM dan Grad-CAM++-nya kosong. Gambar untuk semua tanaman dan tiga model ada di [`figures/xai_per_plant/`](figures/xai_per_plant/).

![Benar lawan salah, jagung, PlantDoc](figures/xai_per_plant/efficientnet_b0-no_preprocessing-flat-seed42/plantdoc/Corn.jpg)

Cara membaca keterangan di gambar per tanaman:

| Teks | Arti |
|---|---|
| `Pred: benar, p = 0,97` | PlantVillage. Prediksi atas 39 kelas dan peluangnya |
| `Restricted: benar, p = 0,01` | PlantDoc. Prediksi setelah dibatasi ke 28 kelas |
| `p label = 0,05` | Tebakan salah: peluang untuk label sebenarnya |
| `Strict: latar tanpa daun, p = 0,90` | PlantDoc. Prediksi atas 39 kelas, hanya ditulis bila berbeda |
| `di daun 87% \| puncak kanan` | PlantVillage. Bagian peta di dalam masker daun, dan letak nilai tertinggi |
| `puncak kanan \| area 32%` | PlantDoc. Area = bagian peta di atas 50% nilai maksimum |
| `peta kosong, strict: latar tanpa daun` | Tidak ada lokasi yang mendukung kelas prediksi, dan prediksi strict berbeda (penyebab a di atas) |
| `peta kosong, tanpa kontribusi positif` | Tidak ada lokasi yang mendukung kelas prediksi, walaupun prediksi strict sama (penyebab b dan c di atas) |

## Menjalankan ulang

```bash
python scripts/download_data.py
bash scripts/s4_run_parallel.sh 42      # latih semua run satu seed, lalu XAI. Ulangi untuk seed 1 dan 2
python scripts/s4_explain.py --pipeline deep_learning --seed 42
python scripts/s4_explain.py --pipeline machine_learning --seed 42
python scripts/s4_explain_heads.py --seed 42
python scripts/s4_background_swap_figure.py   # gambar uji ganti latar, dari maps.npz, tanpa GPU
```

Lalu jalankan notebook dengan `RUN_EXPERIMENTS = False` untuk membuat tabel di `summary/` dan gambar di `figures/`. Checkpoint, `probs.npz`, dan `maps.npz` tidak masuk git.

| Folder | Isi |
|---|---|
| `deep_learning/<run>/`, `machine_learning/<run>/` | `config.json`, `metrics.json`, `history.json` |
| `explainability/<run>/` | sampel, skor per peta (`scores.csv`) |
| `summary/` | semua tabel di README ini |
| `figures/` | gambar ringkasan dan gambar per tanaman |

## Referensi

- Selvaraju dkk. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. ICCV.
- Chattopadhay dkk. (2018). Grad-CAM++: Generalized gradient-based visual explanations for deep convolutional networks. WACV.
- Lerma dan Lucas (2023). Pre or post-softmax scores in gradient-based attribution methods, what is best?
- Wang dkk. (2020). Score-CAM: Score-weighted visual explanations for convolutional neural networks. CVPR Workshops.
- Singh dkk. (2020). PlantDoc: A dataset for visual plant disease detection. CoDS-COMAD.
- Ho-Lam dan Nguyen (2026). TinyCNN: A 193K-parameter network for on-device plant disease detection, with a cross-dataset robustness diagnosis. [arXiv:2609.20290](https://arxiv.org/abs/2609.20290).
