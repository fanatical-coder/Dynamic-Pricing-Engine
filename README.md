# 🚀 Real-Time Dynamic Pricing Engine API

A high-performance machine learning service built with **FastAPI** and **Scikit-Learn** to predict optimal ride prices based on real-time market signals.

## 📊 Performance
- **R² Score:** 0.80
- **Inference Latency:** < 10ms
- **Model:** Random Forest Regressor

## 🛠️ Features
- **Dynamic Scaling:** Integrated `StandardScaler` pipeline for real-time input normalization.
- **Feature Engineering:** Implemented Demand-Supply Ratios and Customer Value Indexes.
- **Validation:** Strict JSON schema enforcement using Pydantic.

## 🚀 How to Run
1. `pip install -r requirements.txt`
2. `uvicorn main:app --reload`
3. Visit `http://127.0.0.1:8000/docs` to test the API!
