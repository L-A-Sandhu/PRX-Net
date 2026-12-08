from pathlib import Path
import json,sys,importlib.util,shutil,os
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/"generated_verified";OUT.mkdir(exist_ok=True)
regions=["02_TEN_Tennessee","03_CENT_Central","05_SE_Southeast"]
def calc(y,p,mean):
 e=y.astype("float64")-p.astype("float64");y=y.astype("float64");p=p.astype("float64")
 return {"RMSE":float(np.sqrt(np.mean(e**2))),"MAE":float(np.mean(np.abs(e))),"MAPE_percent":float(100*np.mean(np.abs(e/y))),"R2":float(1-np.sum(e**2)/np.sum((y-y.mean())**2)),"NRMSE_percent":float(100*np.sqrt(np.mean(e**2))/mean),"NMAE_percent":float(100*np.mean(np.abs(e))/mean)}
def table(df,path,caption):
 cols=["RMSE","MAE","MAPE_percent","R2","NRMSE_percent","NMAE_percent"]
 text=["\\begin{table}[H]","\\centering","\\caption{"+caption+"}","\\small","\\begin{tabular}{lrrrrrr}","\\toprule",r"Model & RMSE & MAE & MAPE (\%) & $R^2$ & NRMSE (\%) & NMAE (\%) \\","\\midrule"]
 best={c:(df[c].max() if c=="R2" else df[c].min()) for c in cols}
 for _,r in df.iterrows():
  vals=[]
  for c in cols:
   v=f"{r[c]:.4f}" if c=="R2" else f"{r[c]:.2f}"
   if r[c]==best[c]:v=r"\textbf{"+v+"}"
   vals.append(v)
  text.append(str(r["Model"])+" & "+" & ".join(vals)+r" \\")
 text+=["\\bottomrule","\\end{tabular}","\\end{table}"]
 path.write_text("\n".join(text)+"\n")
p=ROOT;tar=OUT/"Chapter4/Results_Final";(tar/"Tables").mkdir(parents=True,exist_ok=True)
rows=[];hrows=[]
variant_map={"A1_edRVFL_backbone":"A1 edRVFL","A2_edRVFL_selected_features":"A2 edRVFL-SF","A3_PRR_edRVFL":"A3 PRR-edRVFL"}
a4_check=json.loads((ROOT/"A4_replication/verification.json").read_text())
assert a4_check["all_within_tolerance"],"A4 replicas exceed the declared paper-comparison tolerance"
a4_meta=pd.read_csv(ROOT/"A4_replication/replicated_per_dataset.csv")
for region in regions:
 metadata=json.loads((p/"Process_data"/region/"metadata.json").read_text());mean=metadata["normalization"]["target_mean"]
 y=np.load(p/"Results/PRR_LSTM_ExpGate_Final/Final"/region/"test_true_denorm.npy")
 datasets=[]
 for name,display in [("edRVFL","edRVFL"),("lstm","LSTM"),("tcn","TCN"),("itransformer","iTransformer"),("patchtst","PatchTST")]:
  datasets.append(("sota",display,np.load(p/"generated/predictions"/name/region/"test_prediction_denorm.npy")))
 full=np.load(p/"verification"/f"{region}_reproduced_test.npy")
 datasets.append(("sota","PRX-Net",full))
 for variant,display in variant_map.items():datasets.append(("ablation",display,np.load(p/"generated/ablations"/variant/region/"test_prediction_denorm.npy")))
 for av in ["A4.1","A4.2","A4.3"]:
  label=a4_meta[(a4_meta.Dataset==region)&a4_meta.Model.str.startswith(av)].iloc[0].Model
  datasets.append(("ablation",label,np.load(ROOT/"A4_replication/checkpoints"/av/region/"test_prediction_denorm.npy")))
 datasets.append(("ablation","A5 PRRBM-RRCM",np.load(p/"verification"/f"{region}_A5_reproduced_test.npy")))
 datasets.append(("ablation","A6 PRX-Net",full))
 code=region.split("_")[1];reg=region.split("_",2)[2]
 for group,name,pred in datasets:
  row={"Group":group,"Model":name,"Dataset":region,"Code":code,"Region":reg,**calc(y,pred,mean)};rows.append(row)
  for h in range(6):hrows.append({"Group":group,"Model":name,"Dataset":region,"Code":code,"Region":reg,"Horizon":h+1,**calc(y[:,h],pred[:,h],mean)})
df=pd.DataFrame(rows);hf=pd.DataFrame(hrows)
for group in ["sota","ablation"]:
 g=df[df.Group==group];h=hf[hf.Group==group]
 g.to_csv(tar/"Tables"/f"{group}_all_per_dataset.csv",index=False);h.to_csv(tar/"Tables"/f"{group}_all_horizon.csv",index=False)
 td=tar/"Tables"/group;td.mkdir(exist_ok=True)
 avg=g.groupby("Model",sort=False)[["RMSE","MAE","MAPE_percent","R2","NRMSE_percent","NMAE_percent"]].mean().reset_index()
 avg.to_csv(td/f"{group}_average_metrics.csv",index=False)
 table(avg,td/f"{group}_average_metrics.tex","Checkpoint inference averaged across the three regions.")
 for code in ["TEN","CENT","SE"]:table(g[g.Code==code],td/f"{code}_{group}_metrics.tex",f"Verified checkpoint inference for {code}.")
old=Path.cwd();os.chdir(tar.parent)
try:
 for name in ["make_results_final_colored_horizon_plots_updated.py","make_results_final_wilcoxon_holm.py"]:
  spec=importlib.util.spec_from_file_location("generator",p/"original_generators"/name);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);mod.main()
finally:os.chdir(old)

print("Chapter 4 verified tables and plots generated",flush=True)
