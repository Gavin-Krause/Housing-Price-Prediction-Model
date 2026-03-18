#script for running any identical data 
import  joblib
import pandas as pd

model = joblib.load('random_forest_model.joblib')
preprocessor = joblib.load('pre_processed_data.joblib')

new_data = pd.DataFrame(insertnewdata)

prepped_data = preprocessor(new_data)

prediction = model.predict(prepped_data)

print(prediction)