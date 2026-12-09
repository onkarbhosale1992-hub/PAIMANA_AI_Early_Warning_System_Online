import pandas as pd
def prepare_features(df):
    cols=["original_cost_crore","revised_cost_crore","expenditure_crore","planned_duration_months","elapsed_months","progress_pct","milestones_delayed","contractor_count","land_acquisition_pct","sector","ministry"]
    x=df[cols].copy()
    x["cost_revision_pct"]=(x.revised_cost_crore-x.original_cost_crore)/x.original_cost_crore.clip(lower=1)*100
    x["expenditure_ratio"]=x.expenditure_crore/x.revised_cost_crore.clip(lower=1)
    x["schedule_consumed_pct"]=x.elapsed_months/x.planned_duration_months.clip(lower=1)*100
    x=pd.get_dummies(x,columns=["sector","ministry"],dtype=int)
    return x
