# Round 3 review

**1. Replicates across scenes.** All 90 shipped-model pair edits stayed below 1% on the designated source (median 0.53%). Median target change across scenes was 20.6% (scene medians 4.1–99.6%, 95% scene bootstrap 7.8–38.0%), versus 1.28% for matched random edits. Fresh-seed pairs reached 7.1% (95% interval 3.7–7.6%). The target moved most in 89/90 shipped-model edits. All five peers stayed below 1% in 10/90. In scene 11, CNN 2 moved 35.6% and each peer moved 0.28–0.91%. The 15 excerpts were held out from weight updates for five CNNs. The legacy CNN 2 split is unverified.

**2. Hiding matters.** The source ceiling retained 86% of target change relative to the matched single-target search (95% scene bootstrap 79–101%), versus 40% for fresh-seed pairs. Without that ceiling, the same source was under 1% in 12/90 shipped-model comparisons. Across 45 single-target edits, 24/225 bystander scores and all five peers in 2/45 edits fell below 1%. The target still moved most in 44/45. Selectivity is graded, and the search can quiet a specified peer.

**3. LNP moved less.** The direct search moved the LNP by 9.6% versus 19.5% for the median CNN. Across scenes the median LNP-to-CNN ratio was 46% (95% interval 40–72%) and 78% in raw response RMS (95% interval 66–85%).

**4. Averaging helps on the normalized scale.** Direct optimization moved the six-model mean by 13.0%, versus 8.7% from transferred CNN edits. The paired ratio to the median single CNN was 73% (95% interval 67–83%) normalized and 96% (91–101%) in raw RMS. One direct edit reached 126%.

**Claim.** Use “Small movie edits make models of the same retinal cells disagree.” Pixel RMS leaves visibility unmeasured. Five votes from models trained on the same data, including related architectures, cannot adjudicate the retinal response. The architecture-versus-seed comparison is confounded by training differences. The repeat forecast assumes the predicted changes carry over to a new preparation.

**Precedents.** Cowley et al. perturbed natural images to drive a single compact model's predicted firing up or down. Both directions changed real macaque V4 firing (+83.6% and −33.2% on average). Cite the preprint for this experiment. [Cowley et al., Fig. 2d–f and Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC10690296/)

Cadena et al. fit macaque V1 and V4 readouts from 23 task-trained ResNet-50 networks using natural images. Semantic classification features predicted V4 best. Controversial stimuli are a proposal in the discussion. [Cadena et al.](https://doi.org/10.1371/journal.pcbi.1012056)

Prince et al. synthesized 140 images that drove one macaque anterior IT model up and the other down for seven recording sites, comparing standard and adversarially trained ResNet-50. Recorded responses favored the robust model. Here the contribution is the mouse retinal population test with contrast-capped movies, one model held near its original prediction, and matched transfer, seed, LNP and ensemble comparisons. [Prince et al., Controversial-accentuation experiment](https://www.biorxiv.org/content/10.64898/2026.08.16.745063v1.full)

See the [methods and scene IDs](../research/replication/README.md) and [batch results](../research/replication/results.json). The run covers the 12% cap with one start per scene. LNP pair searches, other caps and retinal recordings were outside this run.
