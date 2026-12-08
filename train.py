"""Train PRX-Net from scratch with the supplied fixed configurations."""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
from pathlib import Path
import argparse,sys,json,pickle
import numpy as np
import torch
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'src'))
from data_io import load_dataset,flatten_y,denormalize_target
from run_full_prr_edrvfl_lstm_hedge_tpe import fit_base_for_dataset,train_lstm_residual,predict_lstm,set_all_seeds
from run_lstm_exponential_gate_from_ablation import run_gate_for_split
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=R/'training_runs/PRX-Net');p.add_argument('--epochs',type=int,default=60);p.add_argument('--patience',type=int,default=10);p.add_argument('--seed',type=int,default=143);p.add_argument('--region',choices=['TEN','CENT','SE']);p.add_argument('--smoke',action='store_true',help='One-region, 128 training windows and reduced backbone; executable check only.');a=p.parse_args()
from bootstrap import ensure_artifacts
ensure_artifacts()
if a.output.exists() and any(a.output.iterdir()):raise SystemExit('Output directory must be empty to protect existing checkpoints.')
a.output.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
regions=['02_TEN_Tennessee','03_CENT_Central','05_SE_Southeast']
for i,reg in enumerate(regions):
 if (a.region and reg.split('_')[1]!=a.region) or (a.smoke and i>0):continue
 ds=load_dataset(R/'Process_data'/reg)
 if a.smoke:
  for split,n in [('train',128),('val',64),('test',64)]:
   setattr(ds,'X_'+split,getattr(ds,'X_'+split)[:n]);setattr(ds,'Y_'+split,getattr(ds,'Y_'+split)[:n])
 cfg=json.loads((R/'Abalation/A5_PRR_edRVFL_RSC_BF_LSTM'/reg/'run_config.json').read_text());fp=cfg['feature_params'];bp=cfg['base_params'];lp=cfg['lstm_params']
 if a.smoke:bp={**bp,'hidden_dim':16,'n_layers':3}
 set_all_seeds(a.seed+i*101)
 ctx=fit_base_for_dataset(ds,fp,bp,a.seed+i*101+400)
 model,hist=train_lstm_residual(ctx['Xtr_seq'],ctx['residual_train'],ctx['Xva_seq'],ctx['residual_val'],lp,a.epochs,a.patience,a.seed+i*101+777,device)
 d=a.output/reg;d.mkdir()
 with (d/'base_prr_edrvfl_model.pkl').open('wb') as f:pickle.dump(ctx['base_model'],f)
 torch.save(model.state_dict(),d/'lstm_residual_model.pt');np.save(d/'feature_mean.npy',ctx['feature_mean']);np.save(d/'feature_std.npy',ctx['feature_std']);hist.to_csv(d/'lstm_training_history.csv',index=False)
 cfg.update(base_params=bp,seed=a.seed+i*101,smoke=a.smoke);(d/'run_config.json').write_text(json.dumps(cfg,indent=2))
 gatecfg=json.loads((R/'Results/PRR_LSTM_ExpGate_Final/Final'/reg/'best_exp_gate_config.json').read_text());(d/'best_exp_gate_config.json').write_text(json.dumps(gatecfg,indent=2));params=gatecfg['best_params'];warm=None
 for split in ['val','test']:
  y=denormalize_target(ds,flatten_y(getattr(ds,'Y_'+split)));base=denormalize_target(ds,ctx['base_'+split]);res=predict_lstm(model,getattr(ds,'X_'+split),device,int(lp['batch_size']))['residual']*ds.target_std
  result=run_gate_for_split(ds,y,base,res,params,warm_gate=warm);warm=result['gate_object']
  np.save(d/f'{split}_prediction_denorm.npy',result['prediction_den']);np.save(d/f'{split}_true_denorm.npy',y)
 print('Saved',reg,'to',d,flush=True)
print('Training complete. Use predict.py --checkpoint-dir with this output for fresh inference.')
