import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pickle
import ollama
import pandas as pd
import numpy as np
import plotly.express as px
from twilio.rest import Client
import requests

TELEGRAM_BOT_TOKEN = "8237402901:AAGxhikoOXxBrKPtRbO9F2K_l5pkzegxmrw"
TELEGRAM_CHAT_ID = "5021738347"

def send_telegram_alert(message):
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": message
    }
    try:
        r = requests.post(url, json=payload)
        return r.status_code
    except Exception as e:
        print("Telegram Error:", e)



st.set_page_config(layout="wide")

    



try:
    with open('best_model.pkl', 'rb') as file:
        model = pickle.load(file)
except:
    st.error("ERROR: best_model.pkl not found.")
    st.stop()

try:
    with open('scaler.pkl', 'rb') as file:
        scaler = pickle.load(file)
except:
    st.error(" ERROR: scaler.pkl not found.")
    st.stop()



feature_names = [
    "CreditScore", "Age", "Tenure", "Balance", "NumOfProducts",
    "EstimatedSalary", "Geography_France", "Geography_Germany", "Geography_Spain",
    "Gender_Female", "Gender_Male", "HasCrCard_0", "HasCrCard_1",
    "IsActiveMember_0", "IsActiveMember_1"
]

scale_vars = ["CreditScore", "EstimatedSalary", "Tenure", "Balance", "Age", "NumOfProducts"]

default_values = [
    600, 30, 2, 8000, 2, 60000,
    True, False, False, True, False, False, True, False, True
]
st.sidebar.image("Pic 1.png", use_container_width=True)  
st.sidebar.header("User Inputs")




st.sidebar.header("User Inputs")

user_inputs = {}

for i, feature in enumerate(feature_names):
    if feature in scale_vars:
        user_inputs[feature] = st.sidebar.number_input(feature, value=default_values[i], step=1)
    elif isinstance(default_values[i], bool):
        user_inputs[feature] = st.sidebar.checkbox(feature, value=default_values[i])
    else:
        user_inputs[feature] = st.sidebar.number_input(feature, value=default_values[i], step=1)

input_data = pd.DataFrame([user_inputs])


input_data_scaled = input_data.copy()
input_data_scaled[scale_vars] = scaler.transform(input_data[scale_vars])
st.image("Pic 2.png", use_container_width=True)  
st.title("Customer Churn Prediction")




st.title("Customer Churn Prediction")

left_col, right_col = st.columns(2)



with left_col:
    st.header("Feature Importance")

    try:
        feature_importance_df = pd.read_excel("feature_importance.xlsx", usecols=["Feature", "Feature Importance Score"])
        fig = px.bar(
            feature_importance_df.sort_values(by="Feature Importance Score", ascending=False),
            x="Feature Importance Score",
            y="Feature",
            orientation="h"
        )
        st.plotly_chart(fig)
    except:
        st.error(" ERROR: feature_importance.xlsx not found.")



def explain_with_ollama(prediction_label, probabilities, importance_text, user_inputs):

    prompt = f"""
    You are an AI assistant. Summarize this churn prediction in simple language.

    CUSTOMER INPUT:
    {user_inputs}

    MODEL OUTPUT:
    Prediction: {prediction_label}
    Churn Probability: {probabilities[1]:.2%}")
    Retain Probability: {probabilities[0]:.2%}")

    


    MOST IMPORTANT FACTORS:
    {importance_text}

    Provide a simple explanation for a non-technical user.
    """

    try:  
        response = ollama.chat(
            model="phi3:mini",
            messages=[{"role": "user", "content": prompt}]
        )
        return response["message"]["content"]

    except Exception as e:
        return f" Ollama Error: {str(e)}"



with right_col:
    st.header("Prediction")

    if st.button("Predict"):

        
        probabilities = model.predict_proba(input_data_scaled)[0]
        prediction = model.predict(input_data_scaled)[0]

        prediction_label = "Churned" if prediction == 1 else "Retain"

        st.subheader(f"Prediction: {prediction_label}")
        st.write(f"Churn Probability: *{probabilities[1]:.2%}*")
        st.write(f"Retention Probability: *{probabilities[0]:.2%}*")
        if prediction == 1:
         

         alert_msg = f"This Customer likely to CHURN!\nChurn Probability: {probabilities[1]:.2%}"
         status = send_telegram_alert(alert_msg)
          
       

        
        st.subheader("Top Factors (From Model Importance)")

        try:
            importances = model.feature_importances_
            imp_df = pd.DataFrame({"Feature": feature_names, "Importance": importances})
            imp_df = imp_df.sort_values(by="Importance", ascending=False)

            st.dataframe(imp_df)

            importance_text = "\n".join(
                [f"{row.Feature}: {row.Importance:.3f}" for row in imp_df.head(6).itertuples()]
            )

        except:
            importance_text = "Model does not support feature_importances_."

        
        st.header("AI Explanation (Ollama)")

        with st.spinner("Generating AI Explanation..."):
            explanation = explain_with_ollama(
                prediction_label,
                probabilities,
                importance_text,
                user_inputs
            )

        st.write(explanation)

        

            
