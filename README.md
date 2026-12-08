# PRX-Net

Implementation and pretrained checkpoints accompanying [Prototype-routed exponential-gated residual learning for multi-horizon regional electricity-load forecasting](https://doi.org/10.1016/j.compeleceng.2026.111557), *Computers and Electrical Engineering*, 140, 111557, 2026.

## Introduction

PRX-Net combines a prototype-routed randomized forecasting backbone, an LSTM residual learner, and a causal exponential previous-error gate. Global and local edRVFL experts estimate load-weather relationships. Recurrent learning estimates the remaining residual, and the gate controls its contribution at each forecast horizon.

## Overall architecture

![Architecture from the paper](figures/architecture.png)

Vector versions are available as [architecture.pdf](figures/architecture.pdf) and [methodology.pdf](figures/methodology.pdf).

## Installation

Create and activate the environment, then install the dependencies from the repository root.

~~~bash
conda create -n prx-net python=3.12 -y
conda activate prx-net
pip install -r requirements.txt
~~~

CUDA inference uses PyTorch 2.5.1. The observed verification environment is recorded in [environment/tested.json](environment/tested.json).

## Data and pretrained models

**Process_data/** contains normalized chronological forecasting windows and metadata for TEN, CENT, and SE. Inputs contain 96 historical hours and outputs contain six forecast horizons with a six-hour stride. Each region includes its normalization metadata.

**Abalation/A5_PRR_edRVFL_RSC_BF_LSTM/** contains the fitted prototype-routed backbones, feature scalers, and residual-model checkpoints used by the complete model. **Results/PRR_LSTM_ExpGate_Final/Final/** contains exponential-gate configurations. **comparison_models/** contains edRVFL, LSTM, TCN, iTransformer, and PatchTST checkpoints for every region. **A4_replication/checkpoints/** contains the three controlled A4 configurations.

Datasets and trained checkpoints are distributed as versioned [release artifacts](https://github.com/L-A-Sandhu/PRX-Net/releases/tag/v1.0.0). Training, prediction, and reproduction commands restore them automatically when required. For private repository access, install GitHub CLI and run gh auth login first. Download checksums are recorded in release_artifacts.json.

## Reproduce all included results

~~~bash
python reproduce.py
~~~

This command runs the proposed model, five comparison models across all three regions, and the included ablation checkpoints. It generates regional and averaged six-metric tables, horizon curves, Wilcoxon–Holm outputs, and verification reports. It performs inference and does not retrain comparison models.

All generated tables and figures use metrics calculated from checkpoint predictions. A4.1 and A4.2 use fixed-configuration training checkpoints, and A4.3 uses the fitted full-model backbone. The labeled tables under paper_reference/ support validation. The generated_verified/ folder contains the inference results.

The exponential gate operates sequentially. Validation forecasts initialize its error memories. Test evaluation updates them after each nonoverlapping six-hour forecast window matures, and the next forecast uses that previous error evidence. Input scalers remain fixed. Normalized errors use the supplied training-target mean.

## Train the proposed model from scratch

~~~bash
python train.py --output training_runs/PRX-Net
~~~

This fits the randomized backbone and LSTM residual learner for all three regions with the supplied fixed configurations. Validation loss selects LSTM checkpoints. Exponential-gate hyperparameters use the supplied configurations, and validation forecasts initialize its error memories. The default recurrent training budget is 60 epochs with patience 10. Options include --epochs, --patience, --seed, and --region TEN. Output folders must be empty, protecting included checkpoints.

~~~bash
python predict.py --checkpoint-dir training_runs/PRX-Net
~~~

Omit --checkpoint-dir for inference using included proposed-model checkpoints. Use reproduce.py for baseline inference. Training checkpoints are saved in the specified output folder.

## Outputs

| Path | Content |
|---|---|
| generated_verified/Chapter4/Results_Final/Tables/ | Regional, average, horizon, and ablation tables in CSV and LaTeX |
| generated_verified/Chapter4/Results_Final/Figures/ | Comparison, ablation, and statistical figures |
| generated/predictions/ | Fresh comparison-model forecasts |
| generated/ablations/ | Fresh ablation forecasts |
| verification/report.json | Proposed-model checkpoint checks |
| chapter4_verification.json | Complete table and figure validation |
| outputs/run_report.json | End-to-end execution status |

## Repository structure

~~~text
src/                    Proposed and comparison-model definitions
configs/                Fixed proposed-model configurations
Process_data/           Regional forecasting windows and metadata
Abalation/              Backbone, residual learner, and ablation artifacts
Results/                Gate configurations and reference arrays
A4_replication/         Controlled A4 checkpoints
comparison_models/      Five comparison models for three regions
verification/           Checkpoint inference implementations
scripts/                Table generation and validation
original_generators/    Horizon and statistical plotting implementations
figures/                Paper architecture and methodology diagrams
train.py                Proposed-model scratch training
predict.py              Proposed-model inference
reproduce.py            One-command complete inference and reporting
~~~

## Citation

See [CITATION.bib](CITATION.bib).

~~~bibtex
@article{haq2026prxnet,
  title={Prototype-routed exponential-gated residual learning for multi-horizon regional electricity-load forecasting},
  author={Haq, Izaz Ul and Liu, Fang and Sidorov, Denis and Zhu, Jiran and Huang, Suzhen and Aslam, Laeeq},
  journal={Computers and Electrical Engineering},
  volume={140},
  pages={111557},
  year={2026},
  doi={10.1016/j.compeleceng.2026.111557}
}
~~~

## Acknowledgement

The README organization follows the [official iTransformer repository](https://github.com/thuml/iTransformer). Definitions retain the research implementations used with the supplied checkpoints and their existing third-party notices.

## Check artifact integrity

~~~bash
python scripts/check_artifacts.py
python scripts/check_artifacts.py --full
~~~

The first command verifies trained-state hashes and data-file sizes. The second also verifies every data-array hash against artifact_manifest.json.

## Comparison-model inference only

~~~bash
python verification/infer_comparisons.py
~~~
