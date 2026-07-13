# Customer Segmentation Using Machine Learning

A machine learning project that segments customers into distinct groups based on **annual income** and **spending behavior**, using **K-Means clustering**. The goal is to turn raw customer data into actionable segments that can guide targeted marketing strategies.

## 📊 Project Overview

- **Type:** Unsupervised Learning / Clustering
- **Algorithm:** K-Means
- **Language:** Python
- **Libraries:** Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn

## 🔍 Workflow

1. **Data Loading & Exploration** — inspect customer demographics (age, income, spending score)
2. **Data Preprocessing** — feature scaling with `StandardScaler`
3. **Optimal Cluster Selection** — Elbow Method (inertia) + Silhouette Score
4. **Model Training** — fit K-Means with the optimal number of clusters
5. **Visualization** — plot customer segments and cluster centroids
6. **Business Insights** — profile each segment and recommend marketing actions

## 📈 Results

The model identified **5 distinct customer segments** with a silhouette score of **0.65**, including:

- **High-value customers** (high income, high spending) — ideal for loyalty programs
- **Cautious high earners** (high income, low spending) — opportunity for targeted promotions
- **Budget-conscious customers** (low income, low spending)
- **Impulsive spenders** (moderate income, high spending)
- **Average customers** (moderate income, moderate spending)

See the full analysis and visualizations in [`Customer_Segmentation.ipynb`](Customer_Segmentation.ipynb).

## 🗂 Project Structure

```
customer-segmentation/
├── data/
│   ├── Mall_Customers.csv          # Raw customer dataset
│   ├── segmented_customers.csv     # Dataset with cluster labels
│   └── cluster_profiles.csv        # Average profile per cluster
├── images/                         # Saved chart images
├── generate_data.py                # Script to generate the dataset
├── customer_segmentation.py        # Standalone analysis script
├── Customer_Segmentation.ipynb     # Main notebook (recommended)
├── requirements.txt
└── README.md
```

## 🚀 How to Run

```bash
git clone https://github.com/<your-username>/customer-segmentation.git
cd customer-segmentation
pip install -r requirements.txt
jupyter notebook Customer_Segmentation.ipynb
```

Or run the standalone script:

```bash
python customer_segmentation.py
```

## 📌 Note on Dataset

This project uses a synthetically generated dataset modeled after the well-known "Mall Customers" dataset structure (CustomerID, Gender, Age, Annual Income, Spending Score), created via `generate_data.py` for demonstration purposes.

## 🔮 Future Improvements

- Add more features (e.g., purchase frequency, product categories) for richer segmentation
- Try alternative algorithms (DBSCAN, Hierarchical Clustering) for comparison
- Deploy as an interactive Streamlit dashboard for non-technical stakeholders
