# Used_Car_Price_Prediction_using_Gradient_Boosting_Regressor_TMP
Used car price prediction for the Indian market using Gradient Boosting on 15,411 CarDekho listings. Covers data checks, feature engineering, target encoding, model comparison, hyperparameter search, SHAP explainability and a price prediction pipeline. The final model achieves a test R² of 0.927. Built with Python and scikit-learn.
# Used Car Price Prediction using Gradient Boosting

A supervised regression project that estimates the fair selling price of a used car in India from its specifications, usage history and market attributes.

## Table of Contents

1. [Problem Statement](#problem-statement)
2. [Dataset](#dataset)
3. [Tech Stack](#tech-stack)
4. [Project Workflow](#project-workflow)
5. [Exploratory Data Analysis](#exploratory-data-analysis)
6. [Data Cleaning and Feature Engineering](#data-cleaning-and-feature-engineering)
7. [Data Preprocessing](#data-preprocessing)
8. [Model Development](#model-development)
9. [Model Explainability](#model-explainability)
10. [Price Prediction Pipeline](#price-prediction-pipeline)
11. [Key Insights and Outcome](#key-insights-and-outcome)
12. [Limitations and Next Steps](#limitations-and-next-steps)

## Problem Statement

The used car market in India is dynamic, fragmented and decentralized. Prices vary widely with factors such as brand, age, engine capacity, fuel efficiency and market conditions. Individual sellers and small dealerships lack a standardized, data-driven benchmark. Overpricing leads to long listing times and lost sales, while underpricing causes direct financial loss.

The objective is to build an end-to-end machine learning model that estimates the selling price of a used car. A Gradient Boosting Regressor is used to capture non-linear relationships and interactions between features.

## Dataset

The data is in `cardekho_imputated.csv`, with 15,411 listings. It covers 32 brands and 120 models and has no missing values.

| Feature | Description |
| --- | --- |
| `car_name` | Full name of the car |
| `brand` | Brand of the car |
| `model` | Model of the car |
| `vehicle_age` | Years since the car was bought |
| `km_driven` | Distance driven in kilometers |
| `seller_type` | Dealer, Individual or Trustmark Dealer |
| `fuel_type` | Petrol, Diesel, CNG, LPG or Electric |
| `transmission_type` | Manual or Automatic |
| `mileage` | Kilometers per litre |
| `engine` | Engine capacity in cc |
| `max_power` | Maximum power in BHP |
| `seats` | Number of seats |
| `selling_price` | Listed sale price in rupees (target) |

The file also contains an `Unnamed: 0` index column, which is removed before modeling.

## Tech Stack

- Language: Python
- Data analysis: pandas, NumPy
- Visualization: Matplotlib, Seaborn
- Modeling, preprocessing and tuning: scikit-learn
- Explainability: SHAP
- Model saving: joblib

## Project Workflow

1. Import the libraries and dataset.
2. Check for duplicates and invalid values.
3. Create new features and explore the data.
4. Split, encode and scale the data.
5. Compare regression models.
6. Tune and train the Gradient Boosting model.
7. Explain the model.
8. Predict prices for sample cars.

## Exploratory Data Analysis

| Aspect | Observation |
| --- | --- |
| Selling price | Heavily right-skewed; median ₹5,56,000, with a few cars near ₹4 crore |
| Log of selling price | Approximately normal |
| Vehicle age | Median of 6 years |
| Kilometers driven | Median of 50,000 km |
| Fuel type | Petrol (7,643) and Diesel (7,419) dominate |
| Transmission | About 79% of cars are manual |
| Brands | Maruti and Hyundai have the most listings |

The log transformation is used for exploration only; the models are trained on the price in rupees.

## Data Cleaning and Feature Engineering

- Duplicate rows are checked.
- Two rows with invalid seat counts are removed, leaving 15,409 listings.
- Selling price, kilometers driven and vehicle age are checked for invalid values; none are found.

Four features are created:

| Feature | Definition |
| --- | --- |
| `age_x_log_km` | Vehicle age multiplied by the log of kilometers driven |
| `power_to_engine` | Maximum power divided by engine capacity |
| `power_per_seat` | Maximum power divided by number of seats |
| `mileage_x_engine` | Mileage multiplied by engine capacity |

## Data Preprocessing

1. `car_name` and the index column are dropped.
2. The data is split 80:20 into training (12,327 rows) and test (3,082 rows) sets.
3. `brand` and `model` are target encoded using mean prices from the training data only.
4. `seller_type`, `fuel_type` and `transmission_type` are one-hot encoded.
5. Numerical features are standardized with `StandardScaler`, fitted on the training data.

The final data has 19 features.

## Model Development

### Evaluation metrics

| Metric | Meaning |
| --- | --- |
| RMSE | Penalizes large pricing errors more heavily |
| MAE | Average pricing error in rupees |
| R² | Share of price variation explained by the model |

### Model comparison (default settings)

| Model | Train R² | Test R² | Test RMSE (₹) | Test MAE (₹) |
| --- | --- | --- | --- | --- |
| Gradient Boosting | 0.968 | 0.927 | 2,11,415 | 1,02,424 |
| Decision Tree | 0.999 | 0.899 | 2,49,409 | 1,16,692 |
| K-Neighbors | 0.898 | 0.866 | 2,86,816 | 1,05,977 |
| Ridge | 0.841 | 0.755 | 3,87,895 | 1,86,795 |
| Linear Regression | 0.841 | 0.755 | 3,87,907 | 1,86,845 |
| Lasso | 0.841 | 0.755 | 3,87,913 | 1,86,853 |

Gradient Boosting is selected for its highest test R² and lowest test RMSE. The Decision Tree shows clear overfitting.

### Hyperparameter search

Randomized Search tries 50 combinations with 5-fold cross-validation, scored by R². The best combination found has 500 estimators and a maximum depth of 8, with a cross-validation R² of 0.901.

### Final model

The final model uses a smaller configuration than the best one found by the search.

| Parameter | Value |
| --- | --- |
| `n_estimators` | 200 |
| `max_depth` | 3 |
| `learning_rate` | 0.05 |
| `subsample` | 0.8 |
| `min_samples_split` | 5 |
| `loss` | `squared_error` |
| `criterion` | `friedman_mse` |

| Result | Training | Test |
| --- | --- | --- |
| R² | 0.968 | 0.927 |
| RMSE (₹) | 1,63,374 | 2,12,258 |

## Model Explainability

Feature importance from the model:

| Feature | Approximate importance |
| --- | --- |
| `model_encoded` | 0.50 |
| `max_power` | 0.20 |
| `age_x_log_km` | 0.13 |
| `brand_encoded` | 0.08 |

SHAP analysis on up to 1,000 test cars shows the direction of these effects:

- Premium models and higher power raise the predicted price.
- Greater combined age and distance driven lowers it.
- Higher-value brands push the price up.
- Older cars and manual transmission lean towards lower prices.

SHAP heatmap and waterfall plots are used to explain individual predictions.

## Price Prediction Pipeline

The model, scaler, encoding maps and column list are saved with joblib. The function `predict_car_price` applies the same preprocessing to a new car and returns its estimated price.

| Input | Value |
| --- | --- |
| Brand and model | Maruti Swift |
| Age and distance | 5 years, 40,000 km |
| Fuel and transmission | Petrol, Manual |
| Engine, power, mileage | 1197 cc, 81.8 BHP, 20 kmpl |
| Seller and seats | Individual, 5 |
| Predicted price | ₹4,75,413 |

## Key Insights and Outcome

Outcome: a price estimation model with a test R² of 0.927 and a reusable prediction pipeline.

Insights:

- The car's model is the strongest price driver, followed by engine power.
- The engineered age and distance feature is more influential than either raw value.
- Gradient Boosting performs much better than the linear models, which indicates non-linear pricing patterns.

## Limitations and Next Steps

Limitations:

- Training performance is higher than test performance, so there is some overfitting.
- Prices are listed prices and may differ from final sale prices.
- The data does not include car condition, location or service history.
- The prediction function does not handle brands or models absent from the training data.

Next steps:

- Compare the searched configuration with the final one on the same metrics.
- Try training on the log of the selling price.
- Handle unseen brands and models in the prediction function.
