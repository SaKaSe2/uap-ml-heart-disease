# Heart Disease Risk Classification Based on Health Indicators Using Feedforward Neural Network, TabNet, and XGBoost with Explainable AI (SHAP)

## 1. Identitas Proyek

| Keterangan | Nilai |
|---|---|
| Author | Rikza Ahmad Nur Muhammad (`202310370311265`) |
| Repository GitHub | `https://github.com/SaKaSe2/uap-ml-heart-disease.git` |
| Live Demo Link | [Hugging Face Space](https://huggingface.co/spaces/Rikza2/cardiorisk-uap) (`https://rikza2-cardiorisk-uap.hf.space`) |
| Dataset | [Heart Disease Health Indicators Dataset (Kaggle)](https://www.kaggle.com/datasets/alexteboul/heart-disease-health-indicators-dataset) |
| Teknologi | Python 3.10 / 3.12 (HF Spaces), Flask, FastAPI, Uvicorn, Gradio SDK, TensorFlow/Keras, PyTorch TabNet, XGBoost, SHAP, Three.js, PDM, Docker |

## 2. Project Description

Penyakit jantung merupakan salah satu penyebab kematian utama di dunia. Deteksi dini berdasarkan indikator kesehatan dasar seperti tekanan darah, kolesterol, BMI, kebiasaan merokok, aktivitas fisik, dan riwayat diabetes dapat membantu mengarahkan individu berisiko tinggi untuk melakukan pemeriksaan lanjutan. Proyek ini membangun aplikasi web skrining risiko penyakit jantung (**CardioRisk**) yang mengklasifikasikan target biner `HeartDiseaseorAttack` (`0` = tidak berisiko/negatif, `1` = berisiko/positif) menggunakan tiga model berbeda yaitu **Feedforward Neural Network (FNN)**, **TabNet**, dan **XGBoost**, serta **Soft-Voting Ensemble** sebagai konsensus terbobot.

Setiap hasil prediksi dilengkapi penjelasan berbasis **Explainable AI (SHAP & TabNet Attention)** serta simulasi interaktif (EKG real-time, Jantung 3D Three.js mode Solid & Translucent X-Ray, dan What-If Lifestyle Simulator) sehingga perilaku model mudah dipahami dan dievaluasi secara transparan.

### Sumber Dataset & Ringkasan EDA

Dataset berasal dari Kaggle: **Heart Disease Health Indicators Dataset** (survei **BRFSS 2015** — Behavioral Risk Factor Surveillance System). Dataset mentah memiliki `22` kolom (`21` fitur indikator kesehatan + `1` target `HeartDiseaseorAttack`).

| Tahap | Nilai |
|---|---|
| Baris awal | `253.680` |
| Baris duplikat dihapus | `23.899` |
| Baris unik setelah pembersihan | `229.781` (`0` missing value) |
| Distribusi kelas unik | `206.064` kelas `0` (`89,68%`) vs `23.717` kelas `1` (`10,32%`) |
| Fitur model (v2) | `28` fitur (`21` fitur asli + `7` fitur klinis turunan) |
| Pembagian data (70/15/15, `SEED=42`) | `160.846` train / `34.467` validasi / `34.468` test |

### Fitur Aplikasi Web Flask (8 Panel)

- **Ringkasan, Dataset & EDA, Visualisasi, Evaluasi Model, Explainable AI:** eksplorasi dataset interaktif (`dataset_summary.json`), grafik Chart.js perbandingan performa & SHAP global, confusion matrix, dan galeri plot evaluasi PNG.
- **Skrining Pasien & Simulasi Jantung 3D (Three.js + `.glb`):**
  - Input 21 fitur + kalkulator BMI + preset risiko dengan streaming progres nyata `0% → 100%` (`/api/predict-stream`).
  - Jantung 3D anatomis 11-struktur (`src/static/models/heart.glb`) dengan mode **Solid** & **Translucent X-Ray** (memperlihatkan rongga bilik dalam, 4 katup, plak aterosklerosis koroner, aliran partikel darah, dan zona iskemia), label callout 3D→2D yang dapat disembunyikan, dan panel inspeksi close-up tiap bagian.
  - Konsensus Soft-Voting Ensemble, indikator model terbaik, Risk Gauge, EKG Canvas, dan XAI Diverging Bars.
- **Simulasi What-If & Dokumentasi:** uji perubahan faktor gaya hidup & klinis dengan perbandingan **Sebelum vs Sesudah** pada risiko, Jantung 3D, dan perubahan atribusi SHAP (`/api/simulate-stream`).

## 3. Installation Steps & Cara Menjalankan

### Prasyarat

- Python `3.10.x`
- Git (dan PDM atau `pip`)
- Dataset `data/heart_disease_health_indicators_BRFSS2015.csv` (sudah tersedia di repositori)

### 3.1 Clone & Instalasi Dependensi

```bash
git clone https://github.com/SaKaSe2/uap-ml-heart-disease.git
cd uap-ml-heart-disease
pip install -r requirements.txt
```

*(Alternatif dengan PDM: `pdm install` sesuai `pyproject.toml`.)*

### 3.2 Artefak Model

Seluruh artefak hasil training v2 di Google Colab T4 GPU sudah tersedia di folder `models/`:

- `scaler.pkl` dan `feature_names.pkl` (`28` fitur)
- `fnn_model.keras` dan `fnn_model.weights.h5`
- `tabnet_model.zip`
- `xgb_model.pkl`
- `metrics_summary.json` dan `dataset_summary.json`
- `models/plots/` (`01_*.png` hingga `09_*.png`)

Jika ingin melatih ulang:
- **Via Google Colab T4 GPU (disarankan):** buka `notebooks/train_uap_colab.ipynb` dengan runtime **T4 GPU**, jalankan seluruh sel (~7,8 menit), lalu ekstrak `export_uap_models.zip` ke `models/`. Bukti eksekusi penuh tersimpan di `notebooks/train_uap_colab_done.ipynb`.
- **Via Lokal:** jalankan `python src/train_models.py` (atau `python src/train_models.py --quick` untuk smoke test cepat).

### 3.3 Menjalankan Server Web Lokal

```bash
pdm run start
# atau langsung via Python:
python src/app.py
```

Buka `http://127.0.0.1:5000` di browser. Endpoint `http://127.0.0.1:5000/health` menampilkan status kesiapan seluruh artefak (`all_ready: true`).

### 3.4 Deploy ke Hugging Face Spaces & Docker

Live demo aktif di [CardioRisk Hugging Face Space](https://huggingface.co/spaces/Rikza2/cardiorisk-uap) (`https://rikza2-cardiorisk-uap.hf.space`) menggunakan **Gradio SDK (Python 3.12, ZeroGPU Free tier)** karena Docker SDK pada Hugging Face Spaces memerlukan paket PRO:

- `app.py` (wrapper deployment Space) me-mount aplikasi Flask (`src/app.py`) ke route utama `/` melalui `FastAPI` + `a2wsgi.WSGIMiddleware` dan `uvicorn` pada port `7860`, disertai hook minimal `@spaces.GPU` + `gr.Blocks` di `/ui` (`ssr_mode=False`) untuk memenuhi pemeriksaan startup ZeroGPU.
- Seluruh artefak biner (`*.pkl`, `*.h5`, `*.zip`, `*.keras`, `*.png`, `*.glb`) dilacak melalui Git LFS (`.gitattributes`).

Alternatif container lokal / cloud via `Dockerfile` (`python:3.10-slim`, port `7860`, Gunicorn `app:app`):

```bash
docker build -t uap-heart-disease .
docker run --rm -p 7860:7860 uap-heart-disease
```

Lalu akses `http://localhost:7860`.

## 4. Model Description & Pipeline Modul 1–6

### 4.1 Preprocessing & Feature Engineering Bebas Data Leakage

- Deduplikasi dilakukan sebelum split agar baris identik tidak bocor antara data latih dan uji.
- `engineer_features()` pada `src/data_prep.py` menambahkan 7 fitur interaksi klinis: `RiskFactorCount`, `Age_x_HighBP`, `Age_x_GenHlth`, `TotalUnhealthyDays`, `LifestyleScore`, `MetabolicRisk`, dan `BMI_Sq_Excess`.
- Pembagian data memakai **stratified split 70/15/15** (`SEED=42`). `StandardScaler` hanya di-`fit` pada data train, dan threshold optimal dicari hanya pada data validasi (bukan test).

### 4.2 Konfigurasi Model (v2)

1. **XGBoost (`tree_method="hist"`):** `n_estimators=1200`, `max_depth=5`, `learning_rate=0.03`, `subsample=0.8`, `colsample_bytree=0.75`, `reg_alpha=1.0`, `reg_lambda=3.0`, `min_child_weight=10`, `gamma=0.2`, `max_delta_step=1`, `scale_pos_weight`, `early_stopping_rounds=50`.
2. **Feedforward Neural Network (FNN):** `Dense 256 -> 128 -> 64 -> 32 -> 1` aktivasi `swish` + output `sigmoid`, L2 `1e-4`, `BatchNormalization`, `Dropout(0.30/0.25/0.15)`, `class_weight="balanced"`, Adam `lr=1e-3`, `EarlyStopping(patience=8)` + `ReduceLROnPlateau`.
3. **TabNet (Transfer Learning Tabular):** Unsupervised `TabNetPretrainer` (`pretraining_ratio=0.5`, maks. 30 epoch) dilanjutkan `TabNetClassifier` (`n_d=24`, `n_a=24`, `n_steps=4`, `gamma=1.4`, `lambda_sparse=1e-4`, `mask_type="entmax"`, `weights=1`, maks. 50 epoch).
4. **Soft-Voting Ensemble:** bobot optimal dicari di data validasi untuk memaksimalkan `ROC-AUC + PR-AUC`, menghasilkan bobot `0.55 XGBoost + 0.40 FNN + 0.05 TabNet`.

### 4.3 Explainable AI (XAI)

- **XGBoost:** `shap.TreeExplainer` (dengan fallback `pred_contribs=True` native XGBoost di backend).
- **FNN:** `shap.GradientExplainer` secara global (`metrics_summary.json`) dan `gradient * input` via `tf.GradientTape` secara lokal di web.
- **TabNet:** `KernelExplainer` untuk SHAP global serta `attention mask` lokal per fitur dalam satuan persen (%).

## 5. Results and Analysis (Test Set: 34.468 Sampel)

Dataset memiliki distribusi tidak seimbang (`89,68%` negatif vs `10,32%` positif), sehingga evaluasi menggunakan **Accuracy**, **Weighted F1**, serta metrik khusus kelas minoritas (**Precision**, **Recall**, **F1 Kelas 1**), **ROC-AUC**, dan **PR-AUC** pada threshold optimal dari data validasi.

| Model | Best Thr | Accuracy | Weighted F1 | Precision (Kls 1) | Recall (Kls 1) | F1 (Kls 1) | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|---|
| **XGBoost** | 0.660 | 0.8248 | 0.8478 | 0.3204 | **0.6220** | 0.4229 | 0.8416 | 0.3729 |
| **FNN** | 0.695 | 0.8396 | 0.8569 | 0.3364 | 0.5694 | 0.4229 | 0.8411 | 0.3752 |
| **TabNet** | 0.670 | **0.8495** | **0.8617** | **0.3440** | 0.5048 | 0.4092 | 0.8335 | 0.3607 |
| **Ensemble** | 0.670 | 0.8298 | 0.8510 | 0.3258 | 0.6068 | **0.4240** | **0.8421** | **0.3753** |

- **Ensemble** mencatat skor diskriminasi terbaik (`ROC-AUC 0.8421`, `PR-AUC 0.3753`, `F1 Kelas 1 0.4240`).
- Di antara model tunggal, **XGBoost** paling baik menangkap pasien berisiko tinggi (`Recall 0.6220`, *False Negative* terendah `1.345`) sekaligus paling cepat dilatih (`18,54 detik`).
- **Perbandingan v1 (21 fitur) vs v2 (28 fitur + tuning):** Feature engineering menaikkan skor puncak ROC-AUC (`0.8413 -> 0.8421`) serta menempatkan fitur turunan `Age_x_GenHlth` (#1), `RiskFactorCount` (#2), dan `MetabolicRisk` (#10) ke Top 10 SHAP global. Sebaliknya, kenaikan kapasitas TabNet (`n_d=24`) membuat TabNet lebih cepat overfit (`ROC-AUC 0.8378 -> 0.8335`), sehingga optimizer Ensemble otomatis memberi bobot kecil (`0.05`) pada TabNet.

## 6. Struktur Proyek

```text
uap-ml-heart-disease/
├── data/
│   └── heart_disease_health_indicators_BRFSS2015.csv
├── models/
│   ├── plots/                   # 9 grafik EDA, training, evaluasi, dan SHAP
│   ├── dataset_summary.json
│   ├── feature_names.pkl
│   ├── fnn_model.keras
│   ├── fnn_model.weights.h5
│   ├── metrics_summary.json
│   ├── scaler.pkl
│   ├── tabnet_model.zip
│   └── xgb_model.pkl
├── notebooks/
│   ├── train_uap_colab.ipynb
│   └── train_uap_colab_done.ipynb
├── src/
│   ├── static/
│   │   ├── models/heart.glb     # Aset 3D jantung anatomis 11 struktur
│   │   ├── app.js
│   │   ├── heart3d.js
│   │   └── style.css
│   ├── templates/
│   │   ├── index.html
│   │   └── partials/            # 8 halaman panel dashboard
│   ├── app.py
│   ├── data_prep.py
│   ├── eval_shap.py
│   ├── generate_heart_glb.py
│   ├── predictor.py
│   ├── schema.py
│   └── train_models.py
├── Dockerfile
├── pyproject.toml
├── requirements.txt
└── README.md
```
