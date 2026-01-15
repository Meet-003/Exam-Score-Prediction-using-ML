# 📊 Exam Score Prediction using Machine Learning (Regression)

This project focuses on predicting **students’ exam scores** based on academic and lifestyle-related factors using **Machine Learning regression models**.  
It demonstrates a complete **end-to-end ML workflow**, from data preprocessing to model evaluation.

This is a Kaggle Dataset which you can download from here [Exam Score Prediction Dataset](https://www.kaggle.com/datasets/kundanbedmutha/exam-score-prediction-dataset)
---

## 🎯 Problem Statement

To predict a student’s **final exam score** using features such as:
- Study hours  
- Attendance percentage  
- Previous academic performance  
- Sleep hours  
- Other student-related attributes  

Since the target variable is **continuous**, this is a **regression problem**.

---

## 🛠️ Technologies Used

- **Python**
- **Pandas**
- **NumPy**
- **Scikit-learn**

---

## 📂 Project Workflow

1. Load and inspect the dataset  
2. Handle categorical variables using **One-Hot Encoding**  
3. Split data into training and testing sets  
4. Apply **feature scaling** using StandardScaler  
5. Train multiple regression models  
6. Evaluate models using appropriate regression metrics  
7. Compare model performance  

---

## 🤖 Machine Learning Models Implemented

- Linear Regression  
- Support Vector Regression (SVR)  
- K-Nearest Neighbors Regressor  
- Random Forest Regressor  

---

## 📈 Evaluation Metrics

The models were evaluated using:
- **Mean Absolute Error (MAE)**
- **Mean Squared Error (MSE)**
- **R² Score**

> Accuracy is **not used**, as it is not suitable for regression problems.

---

## 🏆 Results

Among all the models tested, **Random Forest Regressor** delivered the best overall performance, showing strong predictive capability and robustness.

---

## 🧠 Key Learnings

- Clear distinction between **classification and regression**
- Importance of **feature scaling** for distance-based models
- Proper handling of **categorical features**
- Choosing **correct evaluation metrics** for regression tasks
- Model comparison and selection

---

## 🚀 Future Improvements

- Hyperparameter tuning  
- Feature importance visualization  
- Larger and more diverse datasets  
- Deployment using Flask or FastAPI  

---

## 📌 How to Run the Project

1. Clone the repository  
   ```bash
   git clone <repository-url>
2. Make sure you have all the libraries installed
3. Run the file
