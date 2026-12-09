from pathlib import Path
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from .features import prepare_features
def train_models(df):
    Path("models").mkdir(exist_ok=True)
    X=prepare_features(df)
    y_cost=df["actual_cost_overrun_pct"]
    y_delay=df["actual_delay_months"]
    # Simple demo split; real deployment must use time-aware and project-grouped validation.
    Xtr,Xte,yc_tr,yc_te=train_test_split(X,y_cost,test_size=.25,random_state=42)
    _,_,yd_tr,yd_te=train_test_split(X,y_delay,test_size=.25,random_state=42)
    cost=RandomForestRegressor(n_estimators=180,max_depth=8,random_state=42)
    delay=RandomForestRegressor(n_estimators=180,max_depth=8,random_state=42)
    cost.fit(Xtr,yc_tr); delay.fit(Xtr,yd_tr)
    print("Cost MAE/R2:",mean_absolute_error(yc_te,cost.predict(Xte)),r2_score(yc_te,cost.predict(Xte)))
    print("Delay MAE/R2:",mean_absolute_error(yd_te,delay.predict(Xte)),r2_score(yd_te,delay.predict(Xte)))
    joblib.dump(cost,"models/cost_model.pkl"); joblib.dump(delay,"models/delay_model.pkl")
    joblib.dump(list(X.columns),"models/feature_columns.pkl")
if __name__=="__main__":
    import pandas as pd
    train_models(pd.read_csv("data/projects.csv"))
