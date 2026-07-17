# Benchmarking Perturbation-based xAI

This repository contains the official Pytorch implementation of the paper:
"On the Disagreement in Perturbation-based xAI - Benchmarking Perturbation Choices for Flood Detection from SAR Images".

The code supports training and evaluating semantic-segmentation models, generating perturbation-based relevance maps under different region definitions and replacement strategies, and comparing the resulting explanations through complementary quantitative and qualitative analyses.

## Disagreement among explanations

Perturbation-based explanation methods estimate the relevance of an input region by modifying that region and measuring how strongly the model prediction changes. However, the resulting attribution map strongly depends on the perturbation operator, which is defined by two central parameters:
1. the **patch geomtery**, i.e., the size and shape of the perturbed region, and
2. the **replacement strategy**. 

This repository provides a unified framework for systematically varying these choices and studying how they affect the resulting explanations.

<p align="center">
  <img src="figures/disagreement.png"
       alt="Disagreement among explanations"
       width="50%">
</p>

## Implementation

The implementation includes:
- two segmentation models: **U-Net** and **SegFormer**;
- a sample image from the **Sen1Floods11** [1] SAR flood-mapping dataset;
- perturbation operator definitions:
    - patch geometry: square windows and superpixel segments, varying in size and overlap (square windows only)
    - replacement strategies: 
        - deterministic: constant value, min, max, class mean;
        - stochastic: stochastic constant replacement, patch substitution, pixel shuffling;
- the pertrubation pipeline:
    - forward a sample image and a locally perturebed version of it through the network;
    - compute the difference for the target class probability (original image - perturbed image);
    - define an attribution area, currently the target class;
    - average the probability difference over the attribution area;
    - assign the resulting relevance score to the perturbed region;
    - assemble all regional scores into a full-resolution relevance map;
- a relevance distribution analysis;
- an incremental deleteion-based evaluation; 
- a relevance and image feature analysis using t-SNE;
- a prediction and training-convergence visualization.

###### [1] Bonafilia, D., Tellman, B., Anderson, T., Issenberg, E. 2020. [Sen1Floods11: a georeferenced dataset to train and test deep learning flood algorithms for Sentinel-1](https://github.com/cloudtostreet/Sen1Floods11). The IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Workshops, 2020, pp. 210-211.

## Citation

If you would like to cite this repository, please cite the paper:
```
@misc{schlegel2026disagreementperturbationbasedxai,
      title={On the Disagreement in Perturbation-based xAI -- Benchmarking Perturbation Choices for Flood Detection from SAR Images}, 
      author={Anastasia Schlegel and Ronny Hänsch},
      year={2026},
      eprint={2607.14743},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2607.14743}, 
}
```