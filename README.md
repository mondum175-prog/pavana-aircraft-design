# PAVANA: AI-driven aircraft wing design on consumer hardware

PAVANA is an AI-driven wing design system. It searches the airfoil shape and twist of an airliner wing for lower drag using a GPU surrogate model, a CMA-ES optimizer and the VSPAERO and SU2 flow solvers, all on one home PC. Designs are then checked with real flow solvers against a published, peer-reviewed reference.

**Live site: [pavana-khaki.vercel.app](https://pavana-khaki.vercel.app)** · **Airfoil Lab: [pavana-airfoil-lab.vercel.app](https://pavana-airfoil-lab.vercel.app)** · Submitted to FRONTIER//26 (SHIP track)

![PAVANA](gallery/01-pavana-cover.jpg)

## Results

> **Corrections, 21 and 22 December 2026.** The viscous-drag and induced-drag comparisons with published airfoils have been withdrawn, along with the benchmark score. We are solving the wings again along the full span, and we will share new results once they have been verified. Details are in [CORRECTION.md](CORRECTION.md).

The reference is airfoil **VT/DD 26246** from **SuperFoil**, a peer-reviewed supercritical airfoil dataset from Tsinghua University's AeroLab.

| | |
| --- | --- |
| ![Reference](gallery/03-reference-tsinghua.jpg) | ![Aircraft](gallery/04-perspective-render.jpg) |
| ![Pipeline](gallery/10-pipeline.jpg) | ![Viscous mesh study](gallery/13-viscous.jpg) |
| ![Airfoils at true scale](gallery/07-airfoils-true-scale.jpg) | ![Open data](gallery/14-open-data.jpg) |

## How it works

- **Data.** 218,247 wing trials after removing one repeated shape from 218,248 complete screens. The compiled table contains 164,667 records from five aerospace datasets after removing one duplicate DeepJEB record.
- **Learn.** A deep ensemble in PyTorch on an RTX 4070 predicts a wing's drag from a handful of shape controls, with an uncertainty estimate.
- **Search.** CMA-ES plus model-picked candidates, with 12 to 18 solvers in parallel and automatic plateau detection.
- **Measure.** OpenVSP geometry and VSPAERO at matched lift (CL 0.30, 0.35, 0.40, Mach 0.78).
- **Trim.** A wing-plus-tail solver that holds the target lift with \|Cm\| < 0.001 about the CG.
- **Verify.** SU2 RANS section checks on Gmsh meshes, with mesh-convergence studies.

Everything runs on one Windows PC (RTX 4070, 20 CPU threads, 48 GB memory cap). Runs are resumable, checkpointed and archived with checksums.

## Errors and how we overcame them

- **Our wing runs changed the airfoil at only one station.** A closer review revealed that the airfoil had been changed only at the kink, and that the drag reading was not dependable. We withdrew the induced-drag results and are solving each wing again along the full span.
- **A coarse viscous mesh misled us.** A mesh study showed the coarse SU2 mesh moved drag by about 25%, and on the finest mesh our earlier pick had 7.1% more section drag than the stock airfoil. We dropped it and remapped 96 airfoils on a finer mesh.
- **We compared against the wrong airfoil file.** The viscous runs labelled "published" had used an early PAVANA shape. We withdrew both claims and repeated the comparison with the true VT/DD 26246 shape, where our w2 airfoil has more section drag.
- **Running a CFD campaign on a home PC.** Memory caps, dropped connections and a USB archive drive that corrupted mid-run. We moved to standalone resumable jobs, and a checksum recovery verified 7,772 files.

## What's next

Finish the full-span wing solves, with each airfoil placed at the root, kink and tip and given its own twist search, and verify them on finer meshes. Then add the fuselage, nacelles and thrust to the trim model, run a full 3D viscous check, and take PAVANA from the wing to the whole aircraft.

## What's in this repository

This repository holds the source code for the website, the Airfoil Lab and the ML and optimization pipeline, plus the result data and images. Large solver outputs, trained checkpoints and raw datasets are not included.

| Path | Contents |
| --- | --- |
| `site/` | Source of the PAVANA website ([pavana-khaki.vercel.app](https://pavana-khaki.vercel.app)). `npm run build` writes `dist/`; `node server.js` serves it locally |
| `airfoil-lab/` | Source of the interactive Airfoil Lab ([pavana-airfoil-lab.vercel.app](https://pavana-airfoil-lab.vercel.app)) |
| `ml-pipeline/` | The `pavana_ml` package: VSPAERO bridge, CMA-ES and surrogate search, twist and trim searches, SU2 and ADflow section checks, the 8-gate benchmark, tests, reference airfoils, run reviews and result reports |
| `pristine-skies-research/` | The original pipeline: `run.py`, the structural Qwen3 LoRA beam-selection trainer (`qwen_rl/`), PointNet forward and inverse models and wing-search integrations (`integrations/`), configs and tests |
| `results/` | Benchmark reports, search status files, the surrogate-model accuracy report and the coarse SU2 viscous map. `receipt_path` fields point to local solver folders that aren't included |
| `data/` | The published reference wing's measured drag on the contract mesh |
| `gallery/` | Submission images: results, renders, airfoils and the pipeline |

## Related data

PAVANA Sustainable Aerospace Structures contains 39,994 feasible aluminium box-beam designs. The source repository is private.

## Sources

- **Reference airfoil:** Y. Yang, R. Li, Y. Zhang and H. Chen (AeroLab, Tsinghua University), VT/DD supercritical airfoil set, *Structural and Multidisciplinary Optimization*, Springer, 2026, [doi:10.1007/s00158-026-04259-0](https://link.springer.com/10.1007/s00158-026-04259-0). Airfoil VT/DD 26246 comes from the [SuperFoil dataset](https://huggingface.co/datasets/yunplus/SuperFoil) (CC BY-SA 4.0).
- **Solvers:** [OpenVSP and VSPAERO](https://openvsp.org) (NASA), [SU2](https://doi.org/10.2514/1.J053813), [Gmsh](https://gmsh.info).
- **Machine learning:** [deep ensembles](https://arxiv.org/abs/1612.01474), [CMA-ES](https://arxiv.org/abs/1604.00772), [PyTorch](https://arxiv.org/abs/1912.01703).
- **AI tools:** OpenAI Codex built the original pipeline. Anthropic's Claude rebuilt, re-verified and ran it.

## License

Original PAVANA code, including the showcase site and Airfoil Lab, is licensed under [Apache License 2.0](LICENSE). Third-party code, fonts, datasets and airfoil coordinates retain their respective licenses.

Results and images: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
