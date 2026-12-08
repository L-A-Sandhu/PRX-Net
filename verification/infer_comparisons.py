import os,sys,json,pickle,traceback
os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import torch
torch.set_num_threads(1)
DEVICE=torch.device("cuda" if torch.cuda.is_available() else "cpu")
from data_io import load_dataset,denormalize_target,flatten_y
from run_full_prr_edrvfl_lstm_hedge_tpe import make_tuned_features,apply_standardizer
from run_sota_seqmodels_tpe import build_model,predict_model
OUT=ROOT/"generated";OUT.mkdir(exist_ok=True)
regions=["02_TEN_Tennessee","03_CENT_Central","05_SE_Southeast"]
report={}
for region in regions:
 ds=load_dataset(ROOT/"Process_data"/region)
 for name in ["edRVFL","lstm","tcn","itransformer","patchtst"]:
  key=f"{name}/{region}"
  try:
   d=ROOT/"comparison_models"/name/region
   cfg=json.loads((d/"run_config.json").read_text())
   if name=="edRVFL":
    with (d/"edrvfl_model.pkl").open("rb") as f:model=pickle.load(f)
    phi=make_tuned_features(ds,ds.X_test,cfg["feature_params"])
    phi=apply_standardizer(phi,np.load(d/"feature_mean.npy"),np.load(d/"feature_std.npy"))
    p=model.predict(phi)
   else:
    params=cfg["best_global_params"]
    model=build_model(name,params,ds.X_test.shape[1],6,ds.X_test.shape[2],ds.target_index,42,DEVICE)
    model.load_state_dict(torch.load(d/"model.pt",map_location="cpu",weights_only=True))
    p=predict_model(model,ds.X_test,params,DEVICE)
   den=denormalize_target(ds,p);saved=np.load(d/"test_prediction_denorm.npy")
   truth=denormalize_target(ds,flatten_y(ds.Y_test))
   target=OUT/"predictions"/name/region;target.mkdir(parents=True,exist_ok=True)
   np.save(target/"test_prediction_denorm.npy",den);np.save(target/"test_true_denorm.npy",truth)
   reference_rmse=float(np.sqrt(np.mean((truth-saved)**2)));new_rmse=float(np.sqrt(np.mean((truth-den)**2)));minor=(np.max(np.abs(den-saved))<.002*ds.target_mean and abs(new_rmse-reference_rmse)/reference_rmse<.001)
   report[key]={"status":"passed" if minor else "mismatch","max_abs_MW":float(np.max(np.abs(den-saved))),"RMSE":float(np.sqrt(np.mean((truth-den)**2)))}
  except Exception as e:
   report[key]={"status":"error","error":str(e),"traceback":traceback.format_exc()}
  (OUT/"comparison_verification.json").write_text(json.dumps(report,indent=2))
  print(key,report[key],flush=True)
if any(r["status"]!="passed" for r in report.values()):sys.exit(1)
