import os,sys,json,pickle,traceback
os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from data_io import load_dataset,denormalize_target,flatten_y
from run_full_prr_edrvfl_lstm_hedge_tpe import make_tuned_features,apply_standardizer
report={};OUT=ROOT/"generated"
for region in ["02_TEN_Tennessee","03_CENT_Central","05_SE_Southeast"]:
 ds=load_dataset(ROOT/"Process_data"/region)
 for variant in ["A1_edRVFL_backbone","A2_edRVFL_selected_features","A3_PRR_edRVFL"]:
  key=variant+"/"+region
  try:
   d=ROOT/"Abalation"/variant/region;cfg=json.loads((d/"run_config.json").read_text())
   if "feature_params" not in cfg:cfg=json.loads((ROOT/"Abalation/A5_PRR_edRVFL_RSC_BF_LSTM"/region/"run_config.json").read_text())
   with (d/"edrvfl_model.pkl").open("rb") as f:model=pickle.load(f)
   phi=apply_standardizer(make_tuned_features(ds,ds.X_test,cfg["feature_params"]),np.load(d/"feature_mean.npy"),np.load(d/"feature_std.npy"))
   den=denormalize_target(ds,model.predict(phi)).astype("float32");saved=np.load(d/"test_prediction_denorm.npy")
   report[key]={"status":"passed" if np.allclose(den,saved,rtol=1e-5,atol=.05) else "mismatch","max_abs_MW":float(np.max(np.abs(den-saved)))}
   od=OUT/"ablations"/variant/region;od.mkdir(parents=True,exist_ok=True)
   np.save(od/"test_prediction_denorm.npy",den);np.save(od/"test_true_denorm.npy",denormalize_target(ds,flatten_y(ds.Y_test)))
  except Exception as e:report[key]={"status":"error","error":str(e),"traceback":traceback.format_exc()}
  (OUT/"ablation_verification.json").write_text(json.dumps(report,indent=2));print(key,report[key],flush=True)
sys.exit(0 if all(r["status"]=="passed" for r in report.values()) else 1)
