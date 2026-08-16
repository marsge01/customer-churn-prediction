This project focuses on predicting customer churn for a telecom company using a logistic regression model. It involves data loading, cleaning, exploratory data analysis to understand churn patterns, and building a machine learning pipeline for prediction and model interpretation.  

To install using Colab, download the Jupiter notebook (.ipynb) and the trained model (.pkl).  Place them in the temporary drive.  

A usage example might be to demonstrates how to apply the trained machine learning pipeline to predict churn for a hypothetical new customer. It involves creating a dictionary of features for a new customer, converting this data into a pandas DataFrame, and then feeding this DataFrame into the model_pipeline. The pipeline, which includes the preprocessing steps and the logistic regression classifier, then outputs a prediction indicating whether the new customer is likely to churn ('Yes') or not ('No').

Here's a summary of the key findings from this project:

    Data Overview and Cleaning: The dataset initially contained 7043 customer records and 21 features. A crucial step involved identifying and handling 11 rows where 'TotalCharges' was an empty string, which were then converted to numerical NaNs and dropped, resulting in a cleaned dataset of 7032 records.
    Churn Distribution: Approximately 26.6% of customers in the dataset churned, indicating a class imbalance that was considered during model training.
    Key Drivers of Churn (from EDA & Model Coefficients):
        Contract Type: Customers on 'Month-to-month' contracts showed a significantly higher churn rate compared to those on 'One year' or 'Two year' contracts.
        Internet Service: 'Fiber optic' internet service users had a notable churn rate.
        Tenure: Shorter tenure (fewer months as a customer) was strongly associated with a higher likelihood of churn, and conversely, longer tenure was a strong indicator of retention.
        Monthly and Total Charges: Higher 'MonthlyCharges' and 'TotalCharges' also played a role in predicting churn.
    Model Performance: The logistic regression model achieved an overall accuracy of approximately 80.38% on the test set. While it performed well in predicting 'No Churn' customers (Precision: 0.85, Recall: 0.89), its performance for the 'Churn' class was lower (Precision: 0.65, Recall: 0.57), suggesting room for improvement in identifying churning customers.
The project uses the following libraries:

    kagglehub
    pandas (as pd)
    numpy (as np)
    matplotlib.pyplot (as plt)
    seaborn (as sns)
    sklearn.model_selection.train_test_split
    sklearn.preprocessing.StandardScaler
    sklearn.preprocessing.OneHotEncoder
    sklearn.compose.ColumnTransformer
    sklearn.pipeline.Pipeline
    sklearn.linear_model.LogisticRegression
    sklearn.metrics.accuracy_score
    sklearn.metrics.confusion_matrix
    sklearn.metrics.classification_report
    joblib
