"""Fixed-protocol A4 replication. No hyperparameter or seed is chosen using test errors."""
import os
os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
from pathlib import Path
import sys,json,pickle,inspect,time,hashlib,argparse
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/"src"))
from data_io import load_dataset,flatten_y,denormalize_target
from prr_edrvfl_core import PRREDRVFL
from run_full_prr_edrvfl_lstm_hedge_tpe import make_tuned_features,apply_standardizer
ap=argparse.ArgumentParser();ap.add_argument("--infer-only",action="store_true");args=ap.parse_args()
O=R/"A4_replication";O.mkdir(exist_ok=True)
regions=["02_TEN_Tennessee","03_CENT_Central","05_SE_Southeast"]
protocol={"purpose":"fixed-configuration A4 evaluation","base_source":"fitted backbone actually used by A5/full PRX-Net","regions":regions,"regional_seeds":{"02_TEN_Tennessee":543,"03_CENT_Central":644,"05_SE_Southeast":846},"variant_definitions":{"A4.1":"RSC active; boosting_factor=1","A4.2":"boosting active; skip_mode=sc","A4.3":"RSC and boosting active; reuse original full-model backbone"},"relative_error_tolerance":.02,"R2_absolute_tolerance":.001,"test_data_used_for_training_or_selection":False}
(O/"protocol.json").write_text(json.dumps(protocol,indent=2))
# Phase 1 creates every checkpoint before any test score is calculated.
for reg in regions:
 ds=load_dataset(R/"Process_data"/reg)
 src=R/"Abalation/A5_PRR_edRVFL_RSC_BF_LSTM"/reg
 cfg=json.loads((src/"run_config.json").read_text())
 mu=np.load(src/"feature_mean.npy");sd=np.load(src/"feature_std.npy")
 tr=apply_standardizer(make_tuned_features(ds,ds.X_train,cfg["feature_params"]),mu,sd)
 va=apply_standardizer(make_tuned_features(ds,ds.X_val,cfg["feature_params"]),mu,sd)
 with (src/"base_prr_edrvfl_model.pkl").open("rb") as f:base=pickle.load(f)
 params={k:getattr(base,k) for k in inspect.signature(PRREDRVFL).parameters}
 assert params["seed"]==protocol["regional_seeds"][reg]
 for variant in ["A4.1","A4.2","A4.3"]:
  dest=O/"checkpoints"/variant/reg;dest.mkdir(parents=True,exist_ok=True);checkpoint=dest/"model.pkl"
  if not args.infer_only:
   par=params.copy()
   if variant=="A4.1":par["boosting_factor"]=1.
   if variant=="A4.2":par["skip_mode"]="sc"
   t=time.time()
   model=base if variant=="A4.3" else PRREDRVFL(**par).fit(tr,flatten_y(ds.Y_train))
   with checkpoint.open("wb") as f:pickle.dump(model,f)
   np.save(dest/"feature_mean.npy",mu);np.save(dest/"feature_std.npy",sd)
   val=denormalize_target(ds,model.predict(va))
   truth=denormalize_target(ds,flatten_y(ds.Y_val))
   meta={"variant":variant,"region":reg,"origin":"existing full-model backbone" if variant=="A4.3" else "new fixed-configuration training","parameters":par,"feature_params":cfg["feature_params"],"validation_RMSE":float(np.sqrt(np.mean((truth-val)**2))),"fit_seconds":time.time()-t,"checkpoint_sha256":hashlib.sha256(checkpoint.read_bytes()).hexdigest()}
   (dest/"config.json").write_text(json.dumps(meta,indent=2))
   print("CHECKPOINT",variant,reg,"saved",round(time.time()-t,2),"s",flush=True)
  elif not checkpoint.exists():raise FileNotFoundError(checkpoint)
# Phase 2 reloads checkpoints and evaluates the held-out test set once.
target=pd.read_csv(R/"paper_reference/Results_Final/Tables/ablation_all_per_dataset.csv")
def metrics(y,p,mean):
 e=y.astype("float64")-p.astype("float64");y=y.astype("float64")
 return {"RMSE":float(np.sqrt(np.mean(e**2))),"MAE":float(np.mean(np.abs(e))),"MAPE_percent":float(100*np.mean(np.abs(e/y))),"R2":float(1-np.sum(e**2)/np.sum((y-y.mean())**2)),"NRMSE_percent":float(100*np.sqrt(np.mean(e**2))/mean),"NMAE_percent":float(100*np.mean(np.abs(e))/mean)}
rows=[];hr=[];comparisons=[]
for reg in regions:
 ds=load_dataset(R/"Process_data"/reg);y=denormalize_target(ds,flatten_y(ds.Y_test))
 for variant in ["A4.1","A4.2","A4.3"]:
  dest=O/"checkpoints"/variant/reg
  meta=json.loads((dest/"config.json").read_text())
  with (dest/"model.pkl").open("rb") as f:model=pickle.load(f)
  x=apply_standardizer(make_tuned_features(ds,ds.X_test,meta["feature_params"]),np.load(dest/"feature_mean.npy"),np.load(dest/"feature_std.npy"))
  pred=denormalize_target(ds,model.predict(x)).astype("float32")
  score=metrics(y,pred,ds.target_mean)
  ref=target[(target.Dataset==reg)&target.Model.str.startswith(variant)].iloc[0]
  differences={k:float(score[k]-ref[k]) for k in score}
  relative={k:abs(differences[k])/abs(float(ref[k])) for k in score if k!="R2"}
  passed=all(v<=.02 for v in relative.values()) and abs(differences["R2"])<=.001
  info={"variant":variant,"region":reg,"metrics":score,"paper_metrics":{k:float(ref[k]) for k in score},"differences":differences,"relative_differences":relative,"within_tolerance":passed,"origin":meta["origin"]}
  comparisons.append(info)
  row={"Group":"ablation","Model":str(ref.Model),"Dataset":reg,"Code":reg.split("_")[1],"Region":reg.split("_",2)[2],**score};rows.append(row)
  for h in range(6):hr.append({**{k:v for k,v in row.items() if k not in score},"Horizon":h+1,**metrics(y[:,h],pred[:,h],ds.target_mean)})
  np.save(dest/"test_prediction_denorm.npy",pred);np.save(dest/"test_true_denorm.npy",y)
  print("TEST",variant,reg,json.dumps(info),flush=True)
df=pd.DataFrame(rows);df.to_csv(O/"replicated_per_dataset.csv",index=False)
pd.DataFrame(hr).to_csv(O/"replicated_horizon.csv",index=False)
avg=df.groupby("Model",sort=False)[["RMSE","MAE","MAPE_percent","R2","NRMSE_percent","NMAE_percent"]].mean().reset_index()
avg.to_csv(O/"replicated_average.csv",index=False)
result={"protocol":protocol,"comparisons":comparisons,"all_within_tolerance":all(x["within_tolerance"] for x in comparisons)}
(O/"verification.json").write_text(json.dumps(result,indent=2))
print("AVERAGE RESULTS\n"+avg.to_string(index=False),flush=True)
print("ALL_WITHIN_TOLERANCE",result["all_within_tolerance"],flush=True)
raise SystemExit(0 if result["all_within_tolerance"] else 2)
