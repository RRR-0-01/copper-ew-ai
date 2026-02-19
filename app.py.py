
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt

st.title("Industrial Copper Electrowinning AI System")

# Load Data
data = pd.read_csv("ew_data.csv")

X = data[["Cu_g/L","Acid_g/L","Temp_C","Current_A/m2","Time_hr","Voltage_V"]]
y_energy = data["Energy_kWh/kg"]
y_eff = data["Efficiency_percent"]

model_energy = RandomForestRegressor(n_estimators=200)
model_eff = RandomForestRegressor(n_estimators=200)

model_energy.fit(X,y_energy)
model_eff.fit(X,y_eff)

st.sidebar.header("Enter Plant Parameters")

Cu = st.sidebar.number_input("Cu (g/L)",30.0,60.0,40.0)
Acid = st.sidebar.number_input("Acid (g/L)",140.0,180.0,160.0)
Temp = st.sidebar.number_input("Temperature (°C)",40.0,50.0,45.0)
Current = st.sidebar.number_input("Current Density (A/m2)",220.0,320.0,250.0)
Time = st.sidebar.number_input("Time (hr)",1.0,4.0,2.0)
Voltage = st.sidebar.number_input("Voltage (V)",1.8,2.3,2.05)

if st.sidebar.button("Run Prediction"):

    new_data = np.array([[Cu,Acid,Temp,Current,Time,Voltage]])

    energy = model_energy.predict(new_data)[0]
    eff = model_eff.predict(new_data)[0]

    st.metric("Predicted Energy (kWh/kg)",round(energy,2))
    st.metric("Predicted Efficiency (%)",round(eff,2))

    if eff < 90:
        st.error("Efficiency Low — Check system")
    elif energy > 2.4:
        st.warning("Energy High — Optimize voltage")
    else:
        st.success("System operating normally")

fig, ax = plt.subplots()
ax.scatter(data["Current_A/m2"],data["Energy_kWh/kg"])
ax.set_xlabel("Current Density")
ax.set_ylabel("Energy")
st.pyplot(fig)
