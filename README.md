# PAVANA: AI-driven aircraft wing design on consumer hardware

PAVANA is an AI-driven wing design system. It searches the airfoil shape and twist of an airliner wing for lower drag using a GPU surrogate model, a CMA-ES optimizer and the VSPAERO and SU2 flow solvers, all on one home PC. Every design is then measured by real flow solvers against a published, peer-reviewed reference.

**Live site: [pavana-khaki.vercel.app](https://pavana-khaki.vercel.app)** · **Airfoil Lab: [pavana-airfoil-lab.vercel.app](https://pavana-airfoil-lab.vercel.app)** · Submitted to FRONTIER//26 (SHIP track)

![PAVANA](gallery/01-pavana-cover.jpg)

## Results

> **Correction, 21 December 2026.** Two viscous-drag claims were withdrawn because those runs used the wrong airfoil file. The latest design passes 7 of 8 benchmark gates, and the induced-drag results are unchanged. Details are in [CORRECTION.md](CORRECTION.md).

The reference is airfoil **VT/DD 26246** from **SuperFoil**, a peer-reviewed supercritical airfoil dataset from Tsinghua University's AeroLab. Every comparison uses identical solver settings.

| Result | Measured against | Conditions |
| --- | --- | --- |
| **7.9% less induced drag**, wing alone | VT/DD 26246 on the same wing at its stock twist | VSPAERO, isolated wing, lower at all three lift points; 8.04% on the 19×49 mesh and 7.89% on 25×65 |
| **12.0% less trimmed induced drag**, wing plus tail | VT/DD 26246 on the same wing, trimmed with the same tail | Trimmed to \|Cm\| < 0.001, static margin 16.7%; 11.78% on 19×49 and 11.95% on 25×65 |
| **10.5% less trimmed induced drag** with the latest airfoil, passing 7 of 8 benchmark gates | VT/DD 26246 on the same wing, trimmed with the same tail | VSPAERO; 10.37% on 19×49 and 10.52% on 25×65. The viscous gate is open |
| **5.9% and 4.5% lower trimmed induced drag** for the two leading new airfoils | VT/DD 26246, trimmed | Early coarse-mesh twist searches; finer-mesh confirmation is running |

Each row is its own design and its own measurement. The results cover the wing and horizontal tail.

![Who we beat, and by how much](gallery/02-achievements.jpg)

| | |
| --- | --- |
| ![Reference](gallery/03-reference-tsinghua.jpg) | ![Aircraft](gallery/04-perspective-render.jpg) |
| ![New airfoils](gallery/08-new-airfoils.jpg) | ![Pipeline](gallery/10-pipeline.jpg) |
| ![Wing alone](gallery/11-wing-alone.jpg) | ![Trimmed](gallery/12-trimmed.jpg) |
| ![Viscous](gallery/13-viscous.jpg) | ![Open data](gallery/14-open-data.jpg) |

## How it works

- **Data.** 218,248 solver-measured wing trials, plus a compiled table of 164,668 openly licensed aerospace records from five datasets.
- **Learn.** A deep ensemble in PyTorch on an RTX 4070 predicts a wing's drag from a handful of shape controls, with an uncertainty estimate. On unseen frontier designs its error was about 0.02% of the measured drag range.
- **Search.** CMA-ES plus model-picked candidates, with 12 to 18 solvers in parallel and automatic plateau detection.
- **Measure.** OpenVSP geometry and VSPAERO at matched lift (CL 0.30, 0.35, 0.40, Mach 0.78).
- **Trim.** A wing-plus-tail solver that holds the target lift with \|Cm\| < 0.001 about the CG.
- **Verify.** SU2 RANS section checks on Gmsh meshes, with mesh-convergence studies.

Everything runs on one Windows PC (RTX 4070, 20 CPU threads, 48 GB memory cap). Runs are resumable, checkpointed and archived with checksums.

## Errors and how we overcame them

- **Coarse meshes overstated gains.** The first wing-alone result looked bigger on a coarse mesh (10.8%). Mesh checks became a required step, and the 7.9% gain held across both of the finest meshes.
- **The wing-alone winner lost once the tail was added.** A nose-down pitching moment forces a tail download that the wing must make up. We rebuilt the search around trimmed drag, and the new design cut trimmed induced drag by 12.0%.
- **A coarse viscous mesh misled us.** A mesh study showed the coarse SU2 mesh moved drag by about 25%, and on the finest mesh our earlier pick had 7.1% more section drag than the stock airfoil. We dropped it and remapped 96 airfoils on a finer mesh.
- **We compared against the wrong airfoil file.** The viscous runs labelled "published" had used an early PAVANA shape. We withdrew both claims that relied on it and are repeating the comparison with the true VT/DD 26246 shape.
- **Running a CFD campaign on a home PC.** Memory caps, dropped connections and a USB archive drive that corrupted mid-run. We moved to standalone resumable jobs, and a checksum recovery verified 7,772 files.

## What's next

Finish the finer-mesh twist optimization for the two leading airfoils and verify them on the finest 25×65 mesh. Then add the fuselage, nacelles and thrust to the trim model, run a full 3D viscous check, and take PAVANA from the wing to the whole aircraft.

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

[PAVANA Sustainable Aerospace Structures](https://github.com/mondum175-prog/pavana-sustainable-structures): an openly licensed, independently verified dataset of 39,994 feasible aluminium box-beam designs.

## Sources

- **Reference we beat:** Y. Yang, R. Li, Y. Zhang and H. Chen (AeroLab, Tsinghua University), VT/DD supercritical airfoil set, *Structural and Multidisciplinary Optimization*, Springer, 2026, [doi:10.1007/s00158-026-04259-0](https://link.springer.com/10.1007/s00158-026-04259-0). Airfoil VT/DD 26246 comes from the [SuperFoil dataset](https://huggingface.co/datasets/yunplus/SuperFoil) (CC BY-SA 4.0).
- **Solvers:** [OpenVSP and VSPAERO](https://openvsp.org) (NASA), [SU2](https://doi.org/10.2514/1.J053813), [Gmsh](https://gmsh.info).
- **Machine learning:** [deep ensembles](https://arxiv.org/abs/1612.01474), [CMA-ES](https://arxiv.org/abs/1604.00772), [PyTorch](https://arxiv.org/abs/1912.01703).
- **AI tools:** OpenAI Codex built the original pipeline. Anthropic's Claude rebuilt, re-verified and ran it.

## License

Results and images: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
