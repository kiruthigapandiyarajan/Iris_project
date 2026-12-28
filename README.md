# 🌸 Iris Bloom

### ✨ Interactive Data Analytics & Flower Prediction Dashboard

Iris Bloom is a **Streamlit** web app that cleans and explores the Iris dataset, then predicts a flower's species using **6 machine learning models**. 🌷

---

## 🎯 Features

| 📄 Page | 💡 What you can do |
|---|---|
| 🔐 **Login** | Sign in to open the dashboard |
| 🏠 **Home** | View species cards, key indicators, species distribution and model accuracy |
| 🧹 **Data Cleaning** | Compare the data before and after cleaning |
| ⚙️ **Feature Engineering** | See the scaled and newly created features |
| 📊 **EDA / Graphs** | Explore the data with 6 types of graphs |
| 🔮 **Prediction** | Enter measurements and compare all model predictions |
| 🎯 **Model Evaluation** | Compare accuracy and confusion matrices |

---

## 🌺 Iris Species

| Flower | Species | Petals |
|:---:|---|---|
| 🌸 | **Iris Setosa** | Short |
| 🌺 | **Iris Versicolor** | Medium |
| 🌷 | **Iris Virginica** | Long |

---

## 🤖 Machine Learning Models

| Model | 🧠 How it works |
|---|---|
| 🌳 **Decision Tree** | Follows simple yes/no rules |
| 🌲 **Random Forest** | Combines the votes of many trees |
| 📈 **Logistic Regression** | Estimates the probability of each species |
| 👭 **K-Nearest Neighbors** | Looks at the most similar flowers |
| ✂️ **Support Vector Machine** | Draws boundaries between species |
| 🎲 **Naive Bayes** | Applies probability theory |

📌 The data is split **80% for training** and **20% for testing**.

---

## 🔄 Project Workflow

**📥 Load Data → 🧹 Clean → ⚙️ Engineer Features → 🤖 Train → 📊 Evaluate → 🔮 Predict**

| Step | ✅ Details |
|---|---|
| Missing numbers | Filled with the column mean |
| Missing species | Filled with the most common species |
| Duplicates | Duplicate rows check and removal |
| Unwanted column | `Id` removed |
| Scaling | MinMaxScaler |
| New features | Sepal Area and Petal Area |
| Encoding | LabelEncoder for species |

---

## 🛠️ Tech Stack

| Purpose | Tool |
|---|---|
| 🐍 Language | Python |
| 🖥️ Web app | Streamlit |
| 🗃️ Data handling | Pandas, NumPy |
| 🎨 Visualization | Matplotlib, Seaborn |
| 🤖 Machine learning | Scikit-learn |

---

## 📁 Project Structure

| File | 📝 Description |
|---|---|
| `app.py` | Main app and login |
| `ml_dashboard.py` | Dashboard and ML models |
| `Iris.csv` | Dataset |
| `requirements.txt` | Required libraries |

---

## 🚀 How to Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open 👉 `http://localhost:8501`

---

## 🔮 Future Improvements

- 🌐 Deploy the app online
- 📏 Use cross-validation for more reliable accuracy
- 🧽 Improve the handling of missing species labels

---

<p align="center">💗 Made with Python and Streamlit 💗</p>
