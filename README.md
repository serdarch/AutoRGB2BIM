<!-- AutoRGB2BIM release: begin -->
# AutoRGB2BIM

Monocular RGB images and video to IFC-typed building elements. Explore the RGB point cloud, enriched IFC geometry and low-LOD model for ScanNet v2 **scene0000_00**.

[Explore the 3D scene](https://serdarch.github.io/AutoRGB2BIM/) · [Article DOI](https://doi.org/10.1016/j.autcon.2026.107415) · [Publisher share link](https://authors.elsevier.com/a/1oFIs3IhXN6y4a) · [Supplementary PDF](https://github.com/serdarch/AutoRGB2BIM/blob/main/supplementary/Supplementary_Material.pdf)

[![Animated orbit of the reconstructed scene](docs/media/reconstruction.gif)](https://serdarch.github.io/AutoRGB2BIM/#explorer)

## Run in Colab

| Notebook | Input | Output |
| --- | --- | --- |
| [01 · RGB to IFC](https://colab.research.google.com/github/serdarch/AutoRGB2BIM/blob/main/notebooks/01_RGB_to_IFC_HF.ipynb) | Pinned HF result or an accessible frame bundle | Prepared IFC and point cloud, or a reconstruction with per-frame provenance |
| [02 · Inspect and render](https://colab.research.google.com/github/serdarch/AutoRGB2BIM/blob/main/notebooks/02_Inspect_and_Render_HF.ipynb) | Pinned HF result or a run from notebook 01 | Layered HTML viewer, CPU turntable and optional point-seeded Gaussian render |

The default demo opens prepared research outputs on CPU. Use **reconstruct** in notebook 01 to process actual frames from a source bundle you can access. Source bundles carry RGB, pose, intrinsics, masks and available numerical depth and routing evidence. The report identifies supplied, cached and computed stages. Frame sampling uses original IDs at stride 30 or 60, optional ±1 neighbors and a configurable last frame. The default metric depth interval is 0.30–3.00 m. The triplet calibration modes use registered sensor depth as a reference. Selecting *sensor* fuses measured depth directly.

On a local Python 3.11+ environment install the shared dependencies with `python -m pip install -r requirements.txt`. Open3D is needed for frame fusion. Notebook 01 can enable DINOv3 depth and segmentation providers for missing predictions. Configure your own `DINO_REPO`, `DINO_BACKBONE`, `DINO_SEGMENTOR` and/or `DINO_DEPTHER` paths and install the dependencies of the selected heads. The optional OpenCLIP provider scores image crops on a routing cache miss. Existing route tables retain their source label. [DINOv3 project and weight requests](https://github.com/facebookresearch/dinov3) · [OpenCLIP](https://github.com/mlfoundations/open_clip).

Notebook 02 runs independently. It retrieves the configured HF revision, creates an HTML viewer on CPU and can reuse a supplied render. A fresh Gaussian render requires compatible CUDA, PyTorch and gsplat. The project page also contains the actual archived viewers and animations from the authors’ scene run. The two interactive views expose RGB points and enriched IFC together, and the final low-LOD geometry separately.

## Data and citation

The frame source is ScanNet v2. Obtain access under the original terms. The GNI BIM Dataset includes the BIM Fundamentals subset cited in the article. For an HF release, the pinned dataset revision, subfolder and manifest digest are recorded in `docs/release.json`. Generated geometry and visualization assets accompany the demo. [ScanNet v2](https://www.scan-net.org/ScanNet/) · [GNI BIM Dataset](https://doi.org/10.5281/zenodo.19722012).

Serdar Erişen, Stavros Nousias, André Borrmann and Mansour Mehranfar. *Automated RGB-to-BIM: VLM-guided reconstruction from 2D monocular RGB and video to IFC-typed 3D objects*. Automation in Construction, volume 194 (2027), article 107415. [DOI](https://doi.org/10.1016/j.autcon.2026.107415).

![Graphical abstract of the published framework](docs/media/graphical-abstract.webp)

## Supplementary material and acknowledgements

[Google Drive copy of the supplementary PDF](https://drive.google.com/file/d/14lVJyI9GHFOr6s7dKSTa8uqCUhjP9GHg/view?usp=sharing) · [Repository copy](supplementary/Supplementary_Material.pdf).

The authors sincerely thank Mohammad Reza Kolani (Technical University of Munich) for providing the RoboDog imagery and assisting with data curation.

All rights reserved for the authors’ original project materials. Third-party datasets, model weights, libraries and publisher materials are subject to their respective terms.
<!-- AutoRGB2BIM release: end -->
