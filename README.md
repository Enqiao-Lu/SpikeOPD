# SpikeOPD

**Stable On-Policy Distillation for Autoregressive Spiking Language Models**

🎉 **Accepted by AAAI 2027!** 🎉

![Figure 4 from the paper. The SpikeOPD update combines teacher-guided policy correction, matched-prefix policy anchoring, and layerwise spike regularization.](assets/spikeopd-overview.png)

SpikeOPD adapts a spiking language model to prefixes it generates itself. On each update, a frozen OPT teacher supplies a target distribution over the full vocabulary. A frozen copy of the offline student anchors the active student's policy and firing rates on the same prefixes. Only the active student is updated.

## Training

Install the package with Python 3.10 or later.

```bash
python -m pip install -e .
```

**1. Train the offline student.** SpAD aligns BiSpikCLM with its OPT teacher on FineWeb for 4,000 updates.

```bash
python -m bispikclm.train.train_spad \
  --config configs/bispikclm_opt125m_spad.toml --train
```

**2. Adapt the student on its own continuations.** Initialize both the active student and the frozen reference from the same SpAD checkpoint.

```bash
python -m bispikclm.train.train_spikeopd \
  --config configs/spikeopd_opt125m.toml \
  --resume-from output/bispikclm-opt125m-spad/checkpoint-step-4000.pt --train
```

Each of the 500 updates draws a batch of 480-token FineWeb prompts. The active student samples 32 tokens per prompt at temperature 1.0. The student uses four simulation steps. The training objective is

$$
\mathcal{L} = \mathrm{KL}(p_T \,\|\, q_\theta)
+ 0.75\,\mathrm{KL}(q_\theta \,\|\, q_{\mathrm{ref}})
+ 0.30\,\mathcal{L}_{\mathrm{spk}}.
$$

The KL terms are averaged over the positions that predict the sampled tokens. For decoder layers **3, 6, 9, and 12**, the spike term penalizes firing rates outside the target interval and squared deviations from the reference rate ($\rho=1$).

The [training configurations](configs/) cover 125M, 350M, and 1.3B models. Use the same scale for both stages. The [model](bispikclm/models/), [SpAD loss](bispikclm/distill/spad.py), and [SpikeOPD loss](bispikclm/distill/spikeopd.py) contain the core implementation.

This repository is published without a license.
