# Learned WavLM layer-weighted + CLAP concatenation, BCE only

Owner requested all four folds and clarified **weighted**,19December2026.
WC1 learns13 global softmax weights,shared across recordings,over the existing
projected frontend plus12Transformer pooled states. Initialize the13logits to
zero. Compute raw-state weighted sum inFP32,then the original768→512 adapter/
FP32 L2; concatenate original double-normalized CLAP512 and use1024→64→16→1
classifier.726766trainable parameters,13more than final-layer LC1. No experts,
input-dependent router,text anchors,relations,semantic loss orJS loss.

This is a new isolated fourfold/seed1234 BCE-only control; preserve historical
MoEconcatA2,final-layerLC1 and all other results. The base adapter/head helper
initializes exactly as freshLC1/A2; no trained weights are read. CLAP/WavLM stay
frozen through existing verified up-to10s feature banks. Read main originalDOCX
and supplementary original adapter/ablation sections; later explicit owner
weighted-embedding/BCE-only/single-seed decisions govern this control. Prior
target exposure and capacity differences are disclosed; no target-guided tuning.

Same10s center+two fixedrandomtrain views/centerdev,batch132/accum1/domain-class
replacement/recording-count epochs/AdamW3e-4/wd1e-4/constant/max30/patience5/
source macroEER/tiesearlier/BF16 final scalarlogits/sensitiveFP32. Layer logits
use the same optimizer settings. No per-layer normalization or extra feature
standardization. Full13-state arrays feed both source and target scoring.
Do not average projected layer embeddings or use utterance-dependent weights.

Isolated model/scripts/tests reuse the existing source fitter and shared target
pipeline; bindings restore on exit,shared runtime files unchanged. Source SSH1
workers aF1→F2,bF3→F4. Serialize cache allocation; estimate full arrays+4GiB
allowance+12GiB availableRAM before load. CPU2/zero feature workers/1GiB tensor
cap/2GiB operational GPU allowance perworker+2GiBshared; unknown jobs wait.
Existing payload/crop/revision/canonical/finiteness identities mandatory; no
encoder execution,new cache,download or audio transfer. Discarded actual-source
finite-update/full-source reload before every fresh fit; selected ALL-source
serialized checkpoint bitexact reload/export/exact calibration before publishing.

Source `outputs/experiments/lacf_weighted_concat_bce/WC1_weighted_layer_concat/<fold>/1234/`;
logs/proofs sibling `launch/a/`,`launch/b/`. Local CPU-only PID/startticks-bound
handoff waits original successful controller/group/logger exits/all4fits,transfers
missing-or-identical small outputs/SHA256verifies,CPUprepares and starts SSH2
`lacf-weighted-concat-bce-eval`. Each of4targets needs freshALL-source GPU scores
bitexact and selection/config/recipe/cache/calibration plus existing target
producer/crop/revision/canonical/payload gates. Targets save separately under
`evaluations/WC1_weighted_layer_concat/<fold>/1234/` with launch/progress siblings.

Keep EER/AUROC/raw and separately labelled transductive z1/5/10APCER/BPCER/ACER/
1000conditional class-stratified bootstrapseed2026,fixed model/source calibration/
normalization within resamples,excludingtraininguncertainty. Equal-fold point
averages are not pooled metrics/aggregate confidence intervals. No automatic
retry/resume/overwrite/precisionfallback,extra fits/seeds,jobstop,commit orpush.

```bash
source activate.sh
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
PYTHONPATH="$PWD/src:$PWD" python -B -m scripts.experiments.lacf_weighted_concat_bce.train prepare
tmux new-session -d -s lacf-weighted-concat-bce \
'bash scripts/experiments/lacf_weighted_concat_bce/run.sh train'
```

The configured local handoff owns evaluation launch; do not duplicate it.
CPU synthetic checks do not establish real-source GPU validation passed.
