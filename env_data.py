# IMPORT LIBRARIES
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# LOAD DATASET
df = pd.read_csv("smart_irrigation_dataset.csv")

# DATA PREPROCESSING

# Convert TimeOfDay to numeric
df['TimeOfDay'] = df['TimeOfDay'].map({
    'Morning': 1,
    'Midday': 2,
    'Evening': 3
})

# Convert output labels
df['IrrigationDecision'] = df['IrrigationDecision'].map({
    'No Water': 0,
    'Water': 1
})

# FEATURES & LABEL
X = df[['SoilMoisture(%)', 'Temperature(C)', 'Humidity(%)', 'TimeOfDay']]
y = df['IrrigationDecision']

# SPLIT DATA
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# TRAIN MODEL
model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

# EVALUATE
accuracy = model.score(X_test, y_test)
print("Model Accuracy:", accuracy)

# SAVE MODEL
joblib.dump(model, "irrigation_model.pkl")
print("Model saved successfully!")

# PREDICTION FUNCTION
def predict_irrigation(soil, temp, hum, time):
    time_map = {"Morning":1, "Midday":2, "Evening":3}
    
    input_data = [[soil, temp, hum, time_map[time]]]
    
    prediction = model.predict(input_data)[0]
    
    if prediction == 1:
        return "WATER"
    else:
        return "NO WATER"

# TEST PREDICTION
print("\nTest Prediction:")
result = predict_irrigation(soil=40, temp=35, hum=40, time="Midday")
print("Decision:", result)

# CONTINUOUS LEARNING FUNCTION
def update_model(new_soil, new_temp, new_hum, new_time, decision):

    global df, model

    # Convert inputs
    time_map = {"Morning":1, "Midday":2, "Evening":3}
    decision_map = {"No Water":0, "Water":1}

    new_row = pd.DataFrame([{
        'SoilMoisture(%)': new_soil,
        'Temperature(C)': new_temp,
        'Humidity(%)': new_hum,
        'TimeOfDay': time_map[new_time],
        'IrrigationDecision': decision_map[decision]
    }])

    # Add new data
    df = pd.concat([df, new_row], ignore_index=True)

    # Retrain model
    X = df[['SoilMoisture(%)', 'Temperature(C)', 'Humidity(%)', 'TimeOfDay']]
    y = df['IrrigationDecision']

    model.fit(X, y)

    # Save updated model
    joblib.dump(model, "irrigation_model.pkl")

    print("\nModel updated with new data!")

# SIMULATE NEW DATA
update_model(
    new_soil=35,
    new_temp=33,
    new_hum=45,
    new_time="Midday",
    decision="Water"
)

# TEST AFTER LEARNING 
print("\nAfter Learning:")
result = predict_irrigation(soil=35, temp=33, hum=45, time="Midday")
print("New Decision:", result)