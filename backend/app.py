from fastapi import FastAPI
from pydantic import BaseModel
from sklearn.preprocessing import StandardScaler
import joblib
import pandas as pd
import time

app = FastAPI()
model = joblib.load("dynamic_pricing_model.pkl")
scaler = joblib.load("scaler.pkl")
class RideInput(BaseModel):
    Number_of_Riders: int
    Number_of_Drivers: int
    Expected_Ride_Duration: int
    Average_Ratings: float
    Number_of_Past_Rides: int
    Vehicle_Type: int

@app.post("/predict")
async def predict(data:RideInput):
    start_time = time.time()
    Demand_Supply_Ratio = data.Number_of_Riders / (data.Number_of_Drivers + 1)
    Customer_Value_index = data.Average_Ratings * data.Number_of_Past_Rides
    
    final_features = pd.DataFrame(
        [[
        Demand_Supply_Ratio,            
        data.Expected_Ride_Duration,    
        Customer_Value_index,           
        data.Number_of_Past_Rides,      
        data.Number_of_Drivers,     
        data.Vehicle_Type
    ]],
        columns=['Demand_Supply_Ratio', 'Expected_Ride_Duration', 'Customer_Value_index', 'Number_of_Past_Rides', 'Number_of_Drivers', 'Vehicle_Type']
    )
    processed_features = scaler.transform(final_features)
    predicted_price = model.predict(processed_features)
    
    end_time = time.time()
    latency = (end_time - start_time) * 1000
    
    return {"predicted_price": predicted_price[0],
            "latency_ms": f"{latency:.2f}ms"}
    
    
    
    