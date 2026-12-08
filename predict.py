"""Proposed PRX-Net inference using included or freshly trained checkpoints."""
from pathlib import Path
import argparse,json,pickle,sys,os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np,torch
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'src'))
from data_io import load_dataset,denormalize_target,flatten_y
from run_full_prr_edrvfl_lstm_hedge_tpe import make_tuned_features,apply_standardizer,LSTMResidualLearner,predict_lstm
from run_lstm_exponential_gate_from_ablation import run_gate_for_split
p=argparse.ArgumentParser();p.add_argument('--checkpoint-dir',type=Path);p.add_argument('--output',type=Path,default=R/'outputs/proposed');p.add_argument('--region',choices=['TEN','CENT','SE']);a=p.parse_args();
from bootstrap import ensure_artifacts
ensure_artifacts();torch.set_num_threads(1)
for reg in ['02_TEN_Tennessee','03_CENT_Central','05_SE_Southeast']:
 if a.region and reg.split('_')[1]!=a.region:continue
 d=(a.checkpoint_dir or R/'Abalation/A5_PRR_edRVFL_RSC_BF_LSTM')/reg
 if not d.exists():continue
 ds=load_dataset(R/'Process_data'/reg);cfg=json.loads((d/'run_config.json').read_text())
 if cfg.get('smoke'):
  for split in ['val','test']:
   setattr(ds,'X_'+split,getattr(ds,'X_'+split)[:64]);setattr(ds,'Y_'+split,getattr(ds,'Y_'+split)[:64])
 with (d/'base_prr_edrvfl_model.pkl').open('rb') as f:base=pickle.load(f)
 lp=cfg['lstm_params'];n=lp['lstm_layers'];model=LSTMResidualLearner(ds.X_test.shape[2],6,[lp[f'lstm_units_l{i}'] for i in range(1,n+1)],[lp[f'lstm_activation_l{i}'] for i in range(1,n+1)],lp['lstm_dropout'])
 model.load_state_dict(torch.load(d/'lstm_residual_model.pt',map_location='cpu',weights_only=True));model.eval()
 gatepath=d/'best_exp_gate_config.json' if a.checkpoint_dir else R/'Results/PRR_LSTM_ExpGate_Final/Final'/reg/'best_exp_gate_config.json'
 params=json.loads(gatepath.read_text())['best_params'];warm=None;out=a.output/reg;out.mkdir(parents=True,exist_ok=True)
 for split in ['val','test']:
  x=getattr(ds,'X_'+split);phi=apply_standardizer(make_tuned_features(ds,x,cfg['feature_params']),np.load(d/'feature_mean.npy'),np.load(d/'feature_std.npy'));b=denormalize_target(ds,base.predict(phi));res=predict_lstm(model,x,torch.device('cpu'),256)['residual']*ds.target_std;y=denormalize_target(ds,flatten_y(getattr(ds,'Y_'+split)))
  result=run_gate_for_split(ds,y,b,res,params,warm_gate=warm);warm=result['gate_object'];np.save(out/f'{split}_prediction_denorm.npy',result['prediction_den']);np.save(out/f'{split}_true_denorm.npy',y)
 print(reg,out)
