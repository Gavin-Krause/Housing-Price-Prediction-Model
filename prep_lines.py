import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
import joblib

# single call
def preprocess_data(housing_data):
    num_attr = ['longitude', 'latitude', 'housing_median_age', 'total_rooms', 'total_bedrooms', 'population', 'households', 'median_income']
    cat_attr = ['ocean_proximity']

    # adds bedrooms per person to housing data 
    def add_bedrooms_per_person(data):
        data['bedrooms_per_person'] = data['total_bedrooms'] / data['population']
        return data

    housing_data = housing_data.copy() #make copy to not ruin original data
    housing_data = add_bedrooms_per_person(housing_data)

    num_pipeline = Pipeline(steps=[
        ("impute", SimpleImputer(strategy="median")),
        ("standardize", StandardScaler()),
    ])

    cat_pipeline = Pipeline(steps=[
        ("encoder", OneHotEncoder(sparse_output=False))
    ])

    preprocess = ColumnTransformer([
        ('num_pipeline', num_pipeline, num_attr + ['bedrooms_per_person']),
        ('cat_pipeline', cat_pipeline, cat_attr)
    ])

    prepped_data = preprocess.fit_transform(housing_data)

    return prepped_data

joblib.dump(preprocess_data, 'pre_processed_data.joblib')