# 🌊 Earthquake and Tsunami Prediction using Machine Learning

## 📌 Project Overview
Tsunamis triggered by undersea earthquakes are among the most devastating natural disasters. Current prediction methods often rely on simplified linear parameters, struggling to capture complex geological patterns[cite: 1]. This project aims to develop an advanced machine learning-based early warning system to predict the likelihood of tsunami occurrences using historical seismic data[cite: 1]. 

By emphasizing **Recall (Sensitivity)** as the primary evaluation metric, this system prioritizes public safety by ensuring that actual tsunami events are not missed (minimizing False Negatives)[cite: 1].

## 📊 Dataset
* **Source:** [Global Earthquake Tsunami Risk Assessment Dataset (Kaggle)](https://www.kaggle.com/datasets/ahmeduzaki/global-earthquake-tsunami-risk-assessment-dataset)[cite: 1]
* **Features:** 14 columns including magnitude, depth, significance (sig), intensity (mmi), spatial coordinates (latitude, longitude), and temporal data[cite: 1].
* **Target Variable:** `tsunami` (Binary Classification)[cite: 1].

## ⚙️ Methodology & Pipeline
1. **Data Pre-processing:** 
   * Handled missing values using Mean Imputation[cite: 1].
   * Removed statistical outliers in the `depth` feature using the Interquartile Range (IQR) method to prevent prediction skewing[cite: 1].
   * Applied Label Encoding for categorized magnitudes and Standard Scaling (Z-score Normalization) for numerical features[cite: 1].
2. **Exploratory Data Analysis (EDA):**
   * Identified a critical physical insight: Tsunami events are heavily clustered in the High Magnitude and Shallow Depth regions. Deep-focus earthquakes rarely generate tsunamis due to energy dissipation[cite: 1].
3. **Modeling Strategy:**
   * **Baseline Models:** Logistic Regression, Random Forest, Support Vector Machine (SVM)[cite: 1].
   * **Ensemble Models:** Gradient Boosting Machine (GBM), XGBoost, LightGBM[cite: 1].
   * **Hyperparameter Tuning:** Optimized complex tree parameters via 5-Fold Stratified `GridSearchCV`[cite: 1].

## 🚀 Key Results
Ensemble learning methods significantly outperformed standalone linear algorithms. Below is the final testing performance of the optimized models[cite: 1]:

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **LightGBM (Optimal)** | **0.9554** | **0.9577** | **0.9554** | **0.9556** |
| Random Forest | 0.9535 | 0.8889 | **1.0000** | 0.9412 |
| XGBoost | 0.8992 | 0.9072 | 0.8992 | 0.8930 |
| SVM | 0.8981 | 0.8358 | 0.9180 | 0.8750 |
| GBM | 0.8837 | 0.8852 | 0.8837 | 0.8785 |
| Logistic Regression | 0.8837 | 0.7895 | 0.9375 | 0.8571 |

* **🏆 Top Performer:** **LightGBM** achieved the highest overall accuracy (95.54%) and F1-Score, leveraging its unique leaf-wise tree growth strategy to aggressively reduce loss and capture non-linear spatial dependencies[cite: 1].
* **🛡️ Best Safety Metric:** **Random Forest** achieved a perfect **1.00 Recall**, successfully detecting 100% of tsunami events in the test set[cite: 1].

## 🔍 Feature Importance Insights
* **Spatial & Physical Drivers:** `longitude`, `latitude`, `depth`, and `sig` (seismic significance) emerged as the most influential variables across all tree-based models[cite: 1].
* **Temporal Impact:** Long-term temporal trends (`Year`) contributed meaningfully, while granular time (`Month`) had minimal impact[cite: 1].

## 💻 Tech Stack
* **Language:** Python[cite: 1]
* **Libraries:** Pandas, NumPy, Scikit-learn, XGBoost, LightGBM, Matplotlib, Seaborn[cite: 1]
* **Environment:** Jupyter Notebook / Google Colab[cite: 1]

## 🔮 Future Work
To transition this project from an analytical study to a production-ready application, future iterations will focus on:
* Developing Deep Learning architectures (e.g., LSTM) to process temporal sequences of seismic waves[cite: 1].
* Containerizing the LightGBM model with Docker and deploying it as a real-time web API connected to live USGS (United States Geological Survey) data feeds for real-world disaster management[cite: 1].

---
**Author:** Ali Tosun[cite: 1]