# Customer Churn Prediction

Aplikasi Machine Learning untuk memprediksi kemungkinan pelanggan berhenti berlangganan (*customer churn*) berdasarkan informasi layanan dan karakteristik pelanggan.

Proyek ini dibuat sebagai portofolio untuk mempelajari proses pengembangan Machine Learning, mulai dari eksplorasi data, preprocessing, pelatihan model, evaluasi, hingga implementasi dan interpretasi prediksi menggunakan Explainable AI (SHAP).

## Fitur Utama

- **Dashboard Analisis Pelanggan** — menampilkan distribusi pelanggan dan analisis tingkat churn.
- **Customer Prediction** — memprediksi kemungkinan pelanggan berhenti berlangganan berdasarkan input pengguna.
- **Explainable AI (SHAP)** — menjelaskan kontribusi fitur terhadap hasil prediksi.
- **Model Performance** — menampilkan metrik evaluasi dan perbandingan algoritma.

## Dataset

Menggunakan dataset Telco Customer Churn dengan informasi pelanggan dan layanan telekomunikasi.

- Jumlah data: 7.043 pelanggan.
- Jumlah fitur awal: 21 kolom.
- Target prediksi: `Churn` (Yes/No).

## Metode dan Algoritma

Tahapan pengembangan:

1. Data Understanding dan Exploratory Data Analysis (EDA).
2. Data preprocessing menggunakan `ColumnTransformer`.
3. Standardisasi fitur numerik menggunakan `StandardScaler`.
4. Encoding fitur kategorikal menggunakan `OneHotEncoder`.
5. Pembagian data training dan testing dengan rasio 80:20.
6. Pelatihan dan evaluasi model.

Algoritma yang dibandingkan:
- Logistic Regression
- Random Forest

Logistic Regression dipilih sebagai model utama berdasarkan hasil evaluasi, terutama nilai Recall dan ROC-AUC.

## Hasil Evaluasi

| Metrik | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 73.81% | 77.00% |
| Precision | 50.43% | 55.90% |
| Recall | 78.34% | 63.37% |
| F1 Score | 61.36% | 59.40% |
| ROC-AUC | 84.16% | 82.25% |

## Explainable AI (SHAP)

SHAP digunakan untuk membantu memahami kontribusi masing-masing fitur terhadap hasil prediksi model.

- Nilai SHAP positif mendorong prediksi ke arah Churn.
- Nilai SHAP negatif mendorong prediksi ke arah pelanggan bertahan.
- Besarnya nilai absolut menunjukkan kekuatan kontribusi fitur terhadap output model.

SHAP menjelaskan perilaku prediksi model, bukan membuktikan hubungan sebab-akibat.

## Teknologi yang Digunakan

- Python
- Pandas dan NumPy
- Scikit-learn
- Matplotlib dan Seaborn
- SHAP
- Streamlit
- Joblib
- Jupyter Notebook

## Menjalankan Aplikasi

1. Clone repository:

   ```bash
   git clone [URL_REPOSITORY]
   ```

2. Masuk ke folder proyek:

   ```bash
   cd customer-churn-prediction
   ```

3. Buat virtual environment:

   ```bash
   python -m venv .venv
   ```

4. Aktifkan virtual environment di Windows:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

5. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

6. Jalankan Streamlit:

   ```bash
   streamlit run app/app.py
   ```

## Catatan

Hasil prediksi merupakan estimasi berdasarkan pola pada data pelatihan dan bukan jaminan perilaku pelanggan di dunia nyata.

## Tampilan Aplikasi

### 1. Dashboard Analisis Pelanggan

Dashboard menampilkan ringkasan pelanggan, distribusi churn, serta analisis berdasarkan jenis kontrak, layanan internet, dan lama berlangganan.

![Dashboard Overview](screenshot/dashboard/dashboard-overview.png)

![Distribusi Churn](screenshot/dashboard/churn-distribution.png)

![Analisis Kontrak](screenshot/dashboard/churn-contract.png)

![Analisis Internet](screenshot/dashboard/churn-internet.png)

![Analisis Tenure](screenshot/dashboard/churn-tenure.png)

### 2. Prediksi Customer Churn

Pengguna dapat memasukkan informasi pelanggan untuk mendapatkan estimasi risiko berhenti berlangganan beserta penjelasan menggunakan SHAP.

![Prediction Form](screenshot/prediction/prediction-form-overview.png)

![Prediction Result](screenshot/prediction/prediction-result.png)

![SHAP Explanation](screenshot/prediction/shap-explanation.png)

### 3. Evaluasi Performa Model

Halaman evaluasi menampilkan metrik performa, perbandingan algoritma, dan Confusion Matrix.

![Model Performance](screenshot/performance/performance-model-overview.png)

![Model Comparison](screenshot/performance/model-comparison.png)

![Confusion Matrix](screenshot/performance/confusion-matrix.png)

## Live Demo

Aplikasi Customer Churn Prediction dapat dicoba secara langsung melalui Streamlit Community Cloud.

🚀 **[Buka Aplikasi Customer Churn Prediction](https://customer-churn-prediction-7ocmudtegamxcwrr4jv3om.streamlit.app/)**