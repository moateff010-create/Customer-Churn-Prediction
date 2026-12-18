import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
df =pd.read_excel(r"D:/datasets/Telco_customer_churn.xlsx")
print(df.shape)
print(df.describe())
print(df.info())
print(df.isnull().sum())
print(df.duplicated().sum())
print(df["Churn Value"].value_counts())
print(pd.crosstab(df["Contract"],df["Churn Value"],normalize="index")*100)
df["Tenure Group"] = pd.cut(
    df["Tenure Months"],
    bins= [0,12,24,48,72],
    labels= ["0-12","13-24","25-48","49-72"])
print(pd.crosstab(df["Tenure Group"],df["Churn Value"],normalize="index")*100)
df["Monthly Group"] = pd.qcut(df["Monthly Charges"],
                              q=4,
                              labels=["Low","Medium","High","Very High"])
print(pd.crosstab(df["Monthly Group"],df["Churn Value"],normalize="index")*100)



pd.crosstab(
    df["Contract"],
    df["Churn Value"],
    normalize="index"
).plot(kind="bar")

plt.title("Churn Rate by Contract")
plt.xlabel("Contract")
plt.ylabel("Churn Rate")
plt.legend(title="Churn")
plt.show()
df.boxplot(
    column="Tenure Months",
    by="Churn Value"
)

plt.title("Tenure vs Churn")
plt.suptitle("")
plt.xlabel("Churn")
plt.ylabel("Tenure Months")
plt.show()
df.boxplot(
    column="Monthly Charges",
    by="Churn Value"
)

plt.title("Monthly Charges vs Churn")
plt.suptitle("")
plt.xlabel("Churn")
plt.ylabel("Monthly Charges")
plt.show()
pd.crosstab(
    df["Payment Method"],
    df["Churn Value"],
    normalize="index"
).plot(kind="bar")

plt.title("Churn Rate by Payment Method")
plt.xlabel("Payment Method")
plt.ylabel("Churn Rate")
plt.show()

df["Total Charges"] = pd.to_numeric(df["Total Charges"], errors="coerce")
df["Avg Monthly Spend"] = df["Total Charges"] / df["Tenure Months"].replace(0,1)
df["Is_New_Customer"] = (df["Tenure Months"] <=12).astype(int)

services = [
    "Online Security",
    "Online Backup",
    "Device Protection",
    "Tech Support"
]
df["Num_Support_Services"] = (df[services] =="Yes").sum(axis=1)

x = df.drop(columns=["Churn Value","CustomerID","City","Zip Code","Lat Long","Churn Label","Churn Reason","Churn Score"])
y = df["Churn Value"]

for col in x.select_dtypes(include=["object", "string"]).columns:
    converted = pd.to_numeric(x[col], errors="coerce")
    if converted.notna().mean() > 0.9:
        x[col] = converted


cat_cols = x.select_dtypes(include=["object", "string", "category"]).columns.tolist()
numeric_col = x.select_dtypes(include=["number"]).columns.tolist()

for col in numeric_col:
    x[col] = x[col].fillna(x[col].median())


for col in cat_cols:
    print("\n", col)
    print(pd.crosstab(x[col], y, normalize="index") * 100)

for col in numeric_col:
    print("\n", col)
    print(x.groupby(y)[col].agg(["mean", "median", "std"]))


cat_sizes = {}
for col in cat_cols:
    c = pd.Categorical(x[col].astype(str))
    cat_sizes[col] = len(c.categories)
    x[col] = c.codes

cat_index = [x.columns.get_loc(col) for col in cat_cols]


def to_xgb_types(data):
    data = data.copy()
    for col in numeric_col:
        data[col] = data[col].astype(float)
    for col in cat_cols:
        data[col] = pd.Categorical(
            data[col].round().astype(int),
            categories=list(range(cat_sizes[col])),
        )
    return data

y_proba = np.zeros(len(x))    

from sklearn.model_selection import StratifiedKFold
import xgboost as xgb
import shap
from sklearn.metrics import classification_report,roc_auc_score,accuracy_score,confusion_matrix
from imblearn.over_sampling import SMOTENC

cat_index = [x.columns.get_loc(col) for col in cat_cols]
smote = SMOTENC(categorical_features=cat_index, random_state=42)

skf = StratifiedKFold(n_splits=5,shuffle=True,random_state=42)

for fold,(tr,val) in enumerate (skf.split(x,y)):
    x_train_res,y_train_res = smote.fit_resample(x.iloc[tr],y.iloc[tr])
    print(f"Fold {fold+1}")
    model = xgb.XGBClassifier(
        n_estimators = 1000,
        learning_rate = 0.05,
        max_depth = 7,
        subsample = 0.8,
        colsample_bytree = 0.8,
        tree_method = "hist",
        enable_categorical = True,
        early_stopping_rounds = 300,
        random_state =42,
        eval_metric = "auc"
    )
    model.fit(x_train_res,y_train_res,eval_set = [(x.iloc[val],y.iloc[val])],verbose = 200)
    y_proba[val] = model.predict_proba(x.iloc[val])[:,1]
    print(roc_auc_score(y.iloc[val],y_proba[val]))

y_pred = (y_proba>0.50).astype(int)
print(roc_auc_score(y,y_proba))
print(accuracy_score(y,y_pred))
print(classification_report(y,y_pred))       
print(confusion_matrix(y,y_pred))

# customer_threshold = 0.50
# y_predict = (y_proba>=customer_threshold).astype(int)
# print(classification_report(y_test,y_predict))
# print(f"ROC-AUC Score: {roc_auc_score(y_test,y_proba):.4f}")
explainer = shap.TreeExplainer(model,feature_perturbation="tree_path_dependent")
shap_values = explainer.shap_values(x)
shap.summary_plot(shap_values,x)