# PtM MOR Graph-Enhanced Active Learning: Minimal Code and Data Release

This repository contains the minimal public code and data required to support the machine-learning part of the manuscript:

**Mechanism-Aware Graph-Enhanced Active Learning for Data-Efficient Discovery of CO-Tolerant PtM Local Motifs in Methanol Oxidation**

## Contents

```text
code/
  Rebuilt machine-learning workflow scripts.

data/raw_dft_tables/
  Curated DFT-derived adsorption-energy and motif tables.

data/descriptor_baseline/
  Descriptor baseline, feature ablation, cross-validation, LOAO, and residual-analysis tables.

data/graph_megnet_gp/
  Graph manifest, graph-local descriptors, MEGNet latent vectors, grouped-split audit,
  GP benchmark predictions, and uncertainty diagnostics.

data/active_learning/
  Retrospective active-learning curves, selected samples, recovery records, and configuration.

data/candidate_screening/
  Candidate filtering tables, complete CO-tolerance candidates, single-target CO-weakening motifs,
  and design-rule summaries.

data/figure_source/
  Figure source tables, when available.

docs/
  File inventory and packaging audit.
```

## Adsorption targets

- `CO@Pt`: CO adsorption on Pt sites.
- `OH@Pt`: OH adsorption on Pt sites.
- `OH@M`: OH adsorption on secondary-metal sites.

The OH site-preference energy is defined as:

```text
Delta E_OH^(M-Pt) = E_ads(OH@M) - E_ads(OH@Pt)
```

A negative value indicates that OH adsorption is more favorable on the secondary-metal site.

## Reproduction notes

The scripts preserve the original local workflow used for the manuscript rebuild. A typical order is:

```bash
pip install -r requirements.txt

python code/02_train_descriptor_baselines.py
python code/03_leave_one_alloy_out.py
python code/08_feature_set_ablation.py

python code/13_build_megnet_graph_dataset.py
python code/14_pretrain_megnet_encoder_descriptor_guided_grouped.py
python code/15_extract_megnet_latent_vectors.py
python code/16_train_gp_on_megnet_latent.py

python code/17_retrospective_active_learning.py
python code/18_interpret_active_learning_candidates.py
python code/05_candidate_screening.py
```

Depending on local paths, some scripts may require minor path edits. The released tables provide the curated source data and numerical outputs used to support the manuscript and Supporting Information.

## Excluded files

Large or licensed raw VASP files are intentionally excluded:

```text
POTCAR, WAVECAR, CHGCAR, OUTCAR, vasprun.xml, XDATCAR, AECCAR*, PROCAR, EIGENVAL
```

This package is intended for public review of the machine-learning workflow and curated data, not for redistribution of complete raw DFT outputs.
