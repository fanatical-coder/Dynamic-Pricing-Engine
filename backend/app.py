from fastapi import FastAPI
from pydantic import BaseModel
from sklearn.preprocessing import StandardScaler
import joblib
import numpy as np

app = FastAPI()
model = joblib.load("dynamic_pricing_model.pkl")
class RideInput(BaseModel):
    Number_of_Riders: int
    Number_of_Drivers: int
    Historical_Cost_Of_Ride: float
    Expected_Ride_Duration: int
    Average_Ratings: float
    Number_of_Past_Rides: int

@app.post("/predict")
async def predict(data:RideInput):
    Demand_Supply_Ratio = data.Number_of_Riders / (data.Number_of_Drivers + 1)
    Supply_Gap = data.Number_of_Riders - data.Number_of_Drivers
    Customer_Value_index = data.Average_Ratings * data.Number_of_Past_Rides
    
    final_features = [Demand_Supply_Ratio, Supply_Gap, data.Expected_Ride_Duration, Customer_Value_index]
    final_features_array = np.array(final_features, dtype=float).reshape(1, -1)
    scaler = StandardScaler()
    processed_features = scaler.fit_transform(final_features_array)
    
    predicted_price = model.predict(processed_features)
    
    return {"predicted_price": predicted_price[0]}
    
    
    
    