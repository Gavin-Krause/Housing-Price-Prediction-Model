import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import mean_squared_error
from prep import preprocess_data
from sklearn.ensemble import RandomForestRegressor
import joblib 

housing = pd.read_csv("housing.csv")

train_housing, test_housing = train_test_split(housing, test_size=0.2, random_state=50)

prepped_train = preprocess_data(train_housing)

house = train_housing["median_house_value"]

lin_reg = LinearRegression()

lin_reg.fit(prepped_train, house)

lin_reg_cv_scores = cross_val_score(lin_reg, prepped_train, house)
print(lin_reg_cv_scores)
print('-------')

param = {
    'n_estimators': [50, 100, 200],
    'max_depth': [5, 10, 20],
}

random_forest_reg = RandomForestRegressor()

grid = GridSearchCV(random_forest_reg, param_grid = param , cv = 5, scoring = 'neg_mean_squared_error')

grid.fit(prepped_train, house)

random_forest_cv_scores = cross_val_score(random_forest_reg, prepped_train, house)
print(random_forest_cv_scores)

print(grid.best_params_) #prints {'max_depth': 20, 'n_estimators': 200}


random_forest_reg = RandomForestRegressor(n_estimators=200, max_depth=20) #with the new best parameters from the grid search above

random_forest_reg.fit(prepped_train, house)

random_cv_scores = cross_val_score(random_forest_reg, prepped_train, house)

joblib.dump(random_forest_reg, "random_forest_model.joblib")
