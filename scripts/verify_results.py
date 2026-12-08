from pathlib import Path
import json
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"generated_verified/Chapter4/Results_Final"
report={"chapter":4,"checks":[],"exceptions":[]}
def check(name,condition,details=None):
 report["checks"].append({"check":name,"passed":bool(condition),"details":details})
for file,count in [("generated/comparison_verification.json",15),("generated/ablation_verification.json",9)]:
 d=json.loads((ROOT/file).read_text());check(file,len(d)==count and all(x["status"]=="passed" for x in d.values()),{"runs":len(d)})
d=json.loads((ROOT/"verification/report.json").read_text())
check("PRX-Net full checkpoints",len(d)==3 and all(x["final_matches_saved"] for x in d.values()),{"regions":len(d)})
for group in ["sota","ablation"]:
 actual=pd.read_csv(OUT/"Tables"/f"{group}_all_per_dataset.csv")
 expected=pd.read_csv(ROOT/"paper_reference/Results_Final/Tables"/f"{group}_all_per_dataset.csv")
 errors=[]
 for _,row in actual.iterrows():
  target=expected[(expected.Model==row.Model)&(expected.Dataset==row.Dataset)]
  if len(target)!=1:
   errors.append({"model":row.Model,"region":row.Dataset,"error":"reference row missing"});continue
  target=target.iloc[0]
  for metric in ["RMSE","MAE","MAPE_percent","R2","NRMSE_percent","NMAE_percent"]:
   delta=abs(float(row[metric])-float(target[metric]))
   is_replica=str(row.Model).startswith(("A4.1","A4.2","A4.3"))
   tolerance=(.001 if metric=="R2" else .02*abs(float(target[metric]))) if is_replica else max(1e-4,.001*abs(float(target[metric])))
   if delta>tolerance:
    errors.append({"model":row.Model,"region":row.Dataset,"metric":metric,"generated":float(row[metric]),"paper":float(target[metric])})
 check(group+" six-metric paper comparison",len(errors)==0,{"compared_rows":len(actual),"differences":errors})
# A5 intermediate model is independently loaded during full-model verification.
for region in ["02_TEN_Tennessee","03_CENT_Central","05_SE_Southeast"]:
 new=np.load(ROOT/"verification"/f"{region}_A5_reproduced_test.npy")
 old=np.load(ROOT/"Abalation/A5_PRR_edRVFL_RSC_BF_LSTM"/region/"test_prediction_denorm.npy")
 check("A5 checkpoint "+region,np.allclose(new,old,rtol=1e-5,atol=.05),{"max_abs_MW":float(np.max(np.abs(new-old)))})
for sub in ["sota","ablation"]:
 for stem in [f"{c}_{sub}_top3_horizon_plot" for c in ["TEN","CENT","SE"]]+[f"{sub}_cross_dataset_top3_horizon_plot"]:
  f=OUT/"Figures"/sub/(stem+".pdf");check("figure "+stem,f.exists() and f.stat().st_size>1000)
 f=OUT/"Figures/statistics"/f"{sub}_wilcoxon_holm_rmse.pdf";check("statistical figure "+sub,f.exists() and f.stat().st_size>1000)
 for c in ["TEN","CENT","SE"]:
  f=OUT/"Tables"/sub/f"{c}_{sub}_metrics.tex";check("table "+sub+" "+c,f.exists() and f.stat().st_size>100)
 avg=pd.read_csv(OUT/"Tables"/sub/f"{sub}_average_metrics.csv")
 check("proposed model last in "+sub+" table",str(avg.iloc[-1].Model) in ["PRX-Net","A6 PRX-Net"])
a4=json.loads((ROOT/"A4_replication/verification.json").read_text())
check("A4 controlled replicas within declared paper tolerance",a4["all_within_tolerance"],{"regional_results":len(a4["comparisons"])})
report["notes"]=["A4.1 and A4.2 use fixed-configuration training checkpoints; A4.3 uses the fitted full-model backbone."]
report["verified_scope_passed"]=all(x["passed"] for x in report["checks"])
(ROOT/"chapter4_verification.json").write_text(json.dumps(report,indent=2))
print(json.dumps({"verified_scope_passed":report["verified_scope_passed"],"checks":len(report["checks"]),"failed":[x for x in report["checks"] if not x["passed"]],"exceptions":report["exceptions"]},indent=2),flush=True)
raise SystemExit(0 if report["verified_scope_passed"] else 1)
