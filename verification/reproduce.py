import os
os.environ["OMP_NUM_THREADS"]="1"
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import sys,json,pickle
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import torch
torch.set_num_threads(1)
from data_io import load_dataset,denormalize_target,flatten_y
from run_full_prr_edrvfl_lstm_hedge_tpe import make_tuned_features,apply_standardizer,LSTMResidualLearner,predict_lstm
from run_lstm_exponential_gate_from_ablation import run_gate_for_split
report={}
rows=[]
for region in ["02_TEN_Tennessee","03_CENT_Central","05_SE_Southeast"]:
    ds=load_dataset(ROOT/"Process_data"/region)
    a5=ROOT/"Abalation/A5_PRR_edRVFL_RSC_BF_LSTM"/region
    final=ROOT/"Results/PRR_LSTM_ExpGate_Final/Final"/region
    config=json.loads((a5/"run_config.json").read_text())
    with open(a5/"base_prr_edrvfl_model.pkl","rb") as f: backbone=pickle.load(f)
    mu=np.load(a5/"feature_mean.npy"); sd=np.load(a5/"feature_std.npy")
    lp=config["lstm_params"]; n=lp["lstm_layers"]
    model=LSTMResidualLearner(ds.X_test.shape[2],6,[lp[f"lstm_units_l{i}"] for i in range(1,n+1)],[lp[f"lstm_activation_l{i}"] for i in range(1,n+1)],lp["lstm_dropout"])
    model.load_state_dict(torch.load(a5/"lstm_residual_model.pt",map_location="cpu",weights_only=True))
    model.eval()
    generated={}; details={}
    for split in ["val","test"]:
        x=getattr(ds,"X_"+split)
        phi=apply_standardizer(make_tuned_features(ds,x,config["feature_params"]),mu,sd)
        base=backbone.predict(phi)
        residual=predict_lstm(model,x,torch.device("cpu"),256)["residual"]
        details[split+"_base_max_abs"]=float(np.max(np.abs(base-np.load(a5/f"{split}_base_prediction_norm.npy"))))
        details[split+"_residual_max_abs"]=float(np.max(np.abs(residual-np.load(a5/f"{split}_lstm_residual_hat_norm.npy"))))
        y=denormalize_target(ds,flatten_y(getattr(ds,"Y_"+split)))
        generated[split]=(y,denormalize_target(ds,base),residual*ds.target_std)
    a5pred=(generated["test"][1]+config["candidate_scale"]*generated["test"][2]).astype("float32")
    np.save(ROOT/"verification"/f"{region}_A5_reproduced_test.npy",a5pred)
    params=json.loads((final/"best_exp_gate_config.json").read_text())["best_params"]
    val=run_gate_for_split(ds,*generated["val"],params)
    test=run_gate_for_split(ds,*generated["test"],params,warm_gate=val["gate_object"])
    pred=test["prediction_den"]; truth=generated["test"][0]
    saved=np.load(final/"test_prediction_denorm.npy")
    details["final_max_abs_MW"]=float(np.max(np.abs(pred-saved)))
    details["final_matches_saved"]=bool(np.allclose(pred,saved,rtol=1e-5,atol=.05))
    details["metrics"]={"RMSE":float(np.sqrt(np.mean((truth-pred)**2))),"MAE":float(np.mean(np.abs(truth-pred))),"MAPE":float(100*np.mean(np.abs((truth-pred)/truth))),"R2":float(1-np.sum((truth-pred)**2)/np.sum((truth-truth.mean())**2))}
    details["horizon_average_metrics"]={k:float(np.mean([np.sqrt(np.mean((truth[:,h]-pred[:,h])**2)) if k=="RMSE" else np.mean(np.abs(truth[:,h]-pred[:,h])) for h in range(6)])) for k in ["RMSE","MAE"]}
    np.save(ROOT/"verification"/f"{region}_reproduced_test.npy",pred)
    report[region]=details
    (ROOT/"verification/report.json").write_text(json.dumps(report,indent=2))
    print(region,json.dumps(details),flush=True)
assert all(r["final_matches_saved"] for r in report.values()),"Checkpoint inference differs from saved results"
