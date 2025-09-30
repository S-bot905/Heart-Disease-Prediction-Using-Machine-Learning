
# app.py
import streamlit as st
import pandas as pd
import pickle
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go
import lime
import lime.lime_tabular
import matplotlib.pyplot as plt
# App Config
st.set_page_config(page_title="Heart Disease Prediction", layout="wide")
st.title("❤️ Heart Disease Prediction App")

# Load dataset and model
df = pd.read_csv("E:\Mini Project\heart_disease_new.csv")
with open("E:\Mini Project\XGBClassifier", "rb") as f:
    xgb_model = pickle.load(f)

# Preprocessing
df.drop(['Homocysteine Level', 'Triglyceride Level'], axis=1, inplace=True)
df.fillna({
    'Age': df['Age'].mean(),
    'Blood Pressure': df['Blood Pressure'].ffill(),
    'Cholesterol Level': df['Cholesterol Level'].bfill(),
    'Sleep Hours': df['Sleep Hours'].mean(),
    'BMI': df['BMI'].mean(),
    'CRP Level': df['CRP Level'].ffill(),
    'Fasting Blood Sugar': df['Fasting Blood Sugar'].mean(),
    'Alcohol Consumption': df['Alcohol Consumption'].mode()[0],
    'Sugar Consumption': df['Sugar Consumption'].mode()[0],
}, inplace=True)

# Encode categorical columns
le = LabelEncoder()
categorical_cols = [
    'Gender', 'Stress Level', 'Smoking', 'Family Heart Disease', 'Exercise Habits',
    'Diabetes', 'High Blood Pressure', 'Low HDL Cholesterol', 'High LDL Cholesterol',
    'Alcohol Consumption', 'Sugar Consumption', 'Heart Disease Status'
]
for col in categorical_cols:
    df[col] = le.fit_transform(df[col])

# Train/Test Split
X = df.drop('Heart Disease Status', axis=1)
y = df['Heart Disease Status']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
y_pred = xgb_model.predict(X_test)

# Accuracy and Report
accuracy = accuracy_score(y_test, y_pred)
class_report = classification_report(y_test, y_pred, output_dict=True)

# LabelEncoder for Smoking input
le_smoking = LabelEncoder().fit(['No', 'Yes'])

# Feature Order
feature_order = X.columns.tolist()

# Default values
defaults = {
    'Gender': 0,
    'Stress Level': 1,
    'Exercise Habits': 1,
    'Family Heart Disease': 0,
    'Diabetes': 0,
    'High Blood Pressure': 0,
    'Low HDL Cholesterol': 0,
    'High LDL Cholesterol': 0,
    'Alcohol Consumption': 0,
    'Sugar Consumption': 1,
    'Sleep Hours': 7.0,
    'Fasting Blood Sugar': 90,
    'CRP Level': 1.0
}

# ---------------------- EDA ----------------------
st.header("📊 Exploratory Data Analysis")

# Feature Importance
st.subheader("Feature Importance (XGBoost)")
importance_df = pd.DataFrame({
    'Feature': X.columns,
    'Importance': xgb_model.feature_importances_
}).sort_values(by='Importance', ascending=False)
fig_imp = px.bar(importance_df, x='Importance', y='Feature', orientation='h', title='Feature Importance')
st.plotly_chart(fig_imp)

# ---------------------- Model Performance ----------------------
st.header("✅ Model Performance")
st.write(f"**Accuracy:** {accuracy:.4f}")
st.write("**Classification Report:**")
st.dataframe(pd.DataFrame(class_report).T)

# ---------------------- Prediction Form ----------------------
st.header("🔍 Predict Heart Disease Risk")
with st.form("predict_form"):
    st.subheader("Enter Patient Details")
    age = st.number_input("Age", 18, 100, 50)
    chol = st.number_input("Cholesterol Level (mg/dL)", 100, 400, 200)
    bp = st.number_input("Blood Pressure (mmHg)", 80, 200, 120)
    smoking = st.selectbox("Smoking", ['No', 'Yes'])
    bmi = st.number_input("BMI", 10.0, 50.0, 25.0, step=0.1)
    submit = st.form_submit_button("Predict")

# ---------------------- Prediction Result ----------------------
if submit:
    smoking_val = le_smoking.transform([smoking])[0]
    input_dict = {
        'Age': age,
        'Gender': defaults['Gender'],
        'Blood Pressure': bp,
        'Cholesterol Level': chol,
        'Exercise Habits': defaults['Exercise Habits'],
        'Smoking': smoking_val,
        'Family Heart Disease': defaults['Family Heart Disease'],
        'Diabetes': defaults['Diabetes'],
        'BMI': bmi,
        'High Blood Pressure': defaults['High Blood Pressure'],
        'Low HDL Cholesterol': defaults['Low HDL Cholesterol'],
        'High LDL Cholesterol': defaults['High LDL Cholesterol'],
        'Alcohol Consumption': defaults['Alcohol Consumption'],
        'Stress Level': defaults['Stress Level'],
        'Sleep Hours': defaults['Sleep Hours'],
        'Sugar Consumption': defaults['Sugar Consumption'],
        'Fasting Blood Sugar': defaults['Fasting Blood Sugar'],
        'CRP Level': defaults['CRP Level']
    }

    input_df = pd.DataFrame([input_dict], columns=feature_order)
    prediction = xgb_model.predict(input_df)[0]
    proba = xgb_model.predict_proba(input_df)[0]

    st.header("📌 Prediction Result")
    col1, col2 = st.columns([2, 1])

    with col1:
        if prediction == 1:
            st.markdown(
                """
                <div style='background-color: #ffcccc; padding: 10px; border-radius: 5px;'>
                    <h3 style='color: #d32f2f;'>⚠️ High Risk</h3>
                    <p>This patient is at <strong>high risk</strong> for heart disease.</p>
                </div>
                """, unsafe_allow_html=True
            )
        else:
            st.markdown(
                """
                <div style='background-color: #ccffcc; padding: 10px; border-radius: 5px;'>
                    <h3 style='color: #2e7d32;'>✅ Low Risk</h3>
                    <p>This patient is at <strong>low risk</strong> for heart disease.</p>
                </div>
                """, unsafe_allow_html=True
            )

        st.subheader("Patient Summary")
        st.write(f"- **Age**: {age}")
        st.write(f"- **Cholesterol**: {chol} mg/dL")
        st.write(f"- **Blood Pressure**: {bp} mmHg")
        st.write(f"- **Smoking**: {smoking}")
        st.write(f"- **BMI**: {bmi}")

    with col2:
        st.subheader("Probability")
        st.write(f"Low Risk: **{proba[0]*100:.2f}%**")
        st.write(f"High Risk: **{proba[1]*100:.2f}%**")

        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=proba[1] * 100,
            title={'text': "High Risk Probability (%)"},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': "#d32f2f" if prediction == 1 else "#2e7d32"},
                'steps': [
                    {'range': [0, 50], 'color': "#ccffcc"},
                    {'range': [50, 75], 'color': "#fff9c4"},
                    {'range': [75, 100], 'color': "#ffcccc"},
                ],
                'threshold': {
                    'line': {'color': "black", 'width': 4},
                    'value': 50
                }
            }
        ))
        st.plotly_chart(fig)

    # ---------------------- LIME Explanation ----------------------
    st.subheader("🧠 LIME Explanation")
    lime_expander = st.expander("View LIME Explanation for Prediction")
    with lime_expander:
        lime_explainer = lime.lime_tabular.LimeTabularExplainer(
            training_data=np.array(X_train),
            feature_names=X_train.columns.tolist(),
            class_names=['Low Risk', 'High Risk'],
            mode='classification'
        )
        exp = lime_explainer.explain_instance(
            data_row=input_df.iloc[0].values,
            predict_fn=xgb_model.predict_proba
        )
        fig_lime = exp.as_pyplot_figure()
        st.pyplot(fig_lime)
