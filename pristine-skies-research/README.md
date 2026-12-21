# Pristine Skies research pipeline

This package generates six editable OpenVSP families, evaluates geometry and native aerodynamic diagnostics, preserves failed results and supplies two tested RL interfaces. No aircraft currently satisfies the verification gate. Physical design and fuel-scheduling training commands therefore stop with a precise blocker. Explicit software fixtures exercise both algorithms without entering the aircraft dataset.

## Run from PowerShell

The installed isolated environment is used by the launcher. These commands work from any directory.

```powershell
$psResearch = 'C:/Users/Monish/Documents/Codex/2026-11-07/hi/outputs/Pristine_Skies_Research'
& "$psResearch/Run.ps1" check
& "$psResearch/Run.ps1" baselines --name baselines_v2
& "$psResearch/Run.ps1" evaluate --family PS-RL-B00 --name conventional_v2 --level full --seconds 900 --calls 100
& "$psResearch/Run.ps1" sensitivity --name sensitivity_replay --seconds 300 --calls 0
& "$psResearch/Run.ps1" pilot --name pilot_replay --seconds 900 --calls 100
& "$psResearch/Run.ps1" mesh-check --seconds 240 --calls 3
& "$psResearch/Run.ps1" reference
& "$psResearch/Run.ps1" train-catalog --name catalog_replay
& "$psResearch/Run.ps1" environmental-report --name reference_20261201
& "$psResearch/Run.ps1" train-design --software-smoke --episodes 24
& "$psResearch/Run.ps1" train-scheduling --software-smoke --episodes 24
& "$psResearch/Run.ps1" non-rl --software-smoke --episodes 24
& "$psResearch/Run.ps1" held-out --software-smoke
& "$psResearch/Run.ps1" report --name initial_corrected
```

`non-rl --software-smoke` runs matched-budget fixture comparisons including the learning runs. `held-out` loads the saved weights and makes no training updates. All three smoke seeds are 11, 23 and 37. Omitting `--software-smoke` from training/comparison commands returns exit code 2 until a candidate-bound physical evidence adapter and feasible reference exist. Changing a boolean in a JSON file cannot unlock those environments.

### Catalog geometry pretraining

`train-catalog` uses the sourced [aircraft catalog](https://docs.google.com/spreadsheets/d/1LdQnjMfrHjkv13AR2aZ7FXEUurWcBeAjRgf9zmATXsU/edit#gid=0) snapshot in `data/aircraft_catalog_521.json`. It trains the project's REINFORCE policy to propose wingspan and wing area from takeoff mass, aircraft length, and engine class. Each episode scores four bounded geometry moves against the observed dimensions. Rows missing takeoff mass, aircraft length, or both planform dimensions are excluded. An empty wing-area cell contributes no area loss.

Manufacturer groups are held together across training, validation, and test partitions. The command selects a seed by validation error and checks the saved policy against a linear ridge baseline and a constant catalog estimate on the test group. Use `--catalog` to select another compatible snapshot and `--episodes` to set episodes per seed. The checkpoint in `artifacts/catalog_training/` records source row numbers, input checksum, normalization, policy weights, and held-out predictions. This command uses geometry rewards and makes zero native solver calls. The physical fuel-training command still requires candidate-bound aircraft verification and a matched-mission fuel reference.

### Airfoil shape research

`run.py airfoil` trains and runs a separate two-dimensional airfoil model. The design coordinates describe both surfaces of the section. The PointNet-style forward network learns lift, drag and pitching moment from the geometry and flight conditions. The inverse network proposes three sets of shape coefficients for an aerodynamic target. Tandem training freezes the supervised forward weights and backpropagates target error through that network to the inverse network. A low-rank shape representation keeps the upper and lower surfaces ordered. At inference, an outlying proposal is blended toward its nearest training shape and scored again. Its receipt records the blend, target residuals and evidence classification.

Run these commands from the workspace root with the isolated CUDA training environment.

```powershell
$python = './work/airfoil_tandem/env/Scripts/python.exe'
$pavana = './outputs/Pristine_Skies_Research'
$model = "$pavana/artifacts/airfoil_tandem/transonic-vtdd"
& $python "$pavana/run.py" airfoil predict --model-dir $model --request "$model/example_mach_078/forward-request.json"
& $python "$pavana/run.py" airfoil propose --model-dir $model --request "$model/example_mach_078/inverse-request.json" --output "$model/example_mach_078/proposed"
```

For a fresh transonic fit, supply the pinned dataset and manifest to the same entry point, with a new destination. The transonic data were normalized from SuperFoil VT-DD. The separately trained low-speed model uses the DOE HAM2D transition dataset at Mach 0.1. Each run holds out entire geometry groups and preserves its inputs, weights and metrics. The forward holdout checks predictions against existing CFD labels. The inverse target error measures agreement with the frozen network, and the optional archive replay checks retrieved, previously simulated airfoils where distinct shapes share the same operating conditions. New proposals carry no physical verification. [SuperFoil](https://huggingface.co/datasets/yunplus/SuperFoil) Â· [DOE HAM2D](https://doi.org/10.25984/2222586)

```powershell
& $python "$pavana/run.py" airfoil train `
  --dataset ./work/airfoil_tandem/transonic/superfoil.npz `
  --manifest ./work/airfoil_tandem/transonic/manifest.json `
  --output "$pavana/artifacts/airfoil_tandem/transonic-repeat" `
  --forward-epochs 65 --inverse-epochs 36 --batch-size 256 --seed 71 --device cuda
```

The model abstains from forward requests beyond calibrated geometry, operating conditions or response range. The archived A-71 SC(2)-0412 baseline profile exceeded the transonic geometry support at the example operating point. This research lane makes no solver calls, installs no proposed shape in an aircraft, and does not change the benchmark gates.

### GS-ED fivefold comparison

`run.py gs-ed` uses the historical geometry folds, saved starting shapes, target rows, candidate budgets and checkpoint lineage. It compares the incumbent PointNet forecaster, tandem inverse search and CMA-ES with a geometry-only Gaussian stochastic encoder-decoder. The Gaussian model uses four latent draws during training and a reproducible 16-draw prediction. The runner compares nominal and variance-penalized candidate scoring with uncertainty calibrated on inner validation data. Model weights and per-goal traces default to the registered Seagate path. The JSON summaries under `artifacts/airfoil_fivefold/gs-ed` retain per-fold prediction errors and paired archived outcomes. [Published GS-ED method](https://arxiv.org/html/2601.21956v1#S3.SS2)

```powershell
$python = '../../work/airfoil_tandem/env/Scripts/python.exe'
& $python run.py gs-ed --datasets vspaero-native --device cpu --output 'D:/PAVANA-Archive/Research/GS-ED-repeat'
```

The study uses common inputs with the incumbent models. The paper's additional cruise pressure and skin-friction fields require a comparable prior for each evaluated geometry. A held-out archive score uses an existing solver label for the nearest eligible geometry. Newly generated shapes need fresh aerodynamic verification.

Use `run.py airfoil predict --dataset transonic-vtdd --request <json>` for the selected VT-DD forecaster. Use `run.py airfoil propose --dataset transonic-fixed-lift` or `--dataset subsonic-ham2d` with a request JSON for the selected GS-ED mean Tandem inverse. Inference checks archive conditions and geometry support before scoring. For the running two-control A-71 lane, the pitch-guidance worker uses GS-ED with the uncertainty-aware 30-candidate CMA-ES policy inside its verified training envelope. It sends proposals through the existing solver queue and leaves VSPAERO responsible for acceptance. The expanded and spanwise searches continue to use their own measurements and geometry contracts.


The [December 7 comparison](artifacts/airfoil_fivefold/2026-12-07/README.md) repeats the four matched archive tests with frozen checkpoints and reports new 3D and scalar Wind AI fits. The [publication registry](artifacts/airfoil_fivefold/2026-12-07/benchmark-frontier.json) binds each reference to its metric, solver, mesh assumptions and operating points.

### Viscous airfoil research

`Run-ViscousAirfoilResearch.ps1 -Action Start` registers a resumable local SU2 worker. It reads the original VSPAERO candidate geometry receipts, generates a viscous SU2 mesh, and tests each shortlisted section at the paper's paired cruise and high-lift conditions. The research folder on Seagate records each solver attempt, the configuration, matched lift and the upper-surface directional separation measure. The current SU2 method estimates the first adjacent element state from its conservative nodal solution. Cross-solver use through `run.py airfoil-separation faces` requires actual cell-centered viscous wall data and its face normals and areas. VSPAERO remains the existing 3D induced-drag and pitch workflow, and the project retains its complete-aircraft acceptance tests. [Separation method](https://doi.org/10.2514/1.C037365)

`Run-SeagateMaintenance.ps1 -Action Status` reports verified cold-data and periodic backup operations. The wing review optionally refreshes fixed public or synthetic ranking advice with Nemotron 3 Ultra. Live aircraft data stays with the local native evaluators.


### Wind AI Bench replication

Run from `Pristine_Skies_Research` with the airfoil Python environment. `acquire` requires `h5py` and the existing pinned HAM2D coordinates. It downloads the public fully turbulent scalar force labels at Mach 0.10 and Reynolds number 3 million using bounded HTTP ranges.

```powershell
$python = '../../work/airfoil_tandem/env/Scripts/python.exe'
& $python run.py windai acquire
& $python run.py windai compare --device cuda --epochs 36 --seeds 11 23 37 --output ./artifacts/airfoil_tandem/windai-repeat
```

The comparison tests MLP, PointNet, and camber/thickness kernel predictors on the 60 airfoils identified by the authors' validation code. Fit and validation IDs are seeded and disjoint, and the test IDs remain fixed across the 5, 20, 55 and 150 geometry budgets. The report includes separate scalar lift, drag and moment metrics plus checkpoints and test predictions. The paper's field reconstruction and vorticity-derived lift require a separate evaluation. [Author protocol](https://arxiv.org/html/2504.15993v2#S3) Â· [PAVANA research frontier](artifacts/airfoil_tandem/windai-paper-method/RESEARCH_FRONTIER.md)

`Run-WindAIFieldAcquisition.ps1` stages the first geometry budget and fixed holdout as verified field shards on the registered Seagate. The pressure lift audit in `integrations.windai_pressure_lift` reads those shards, reconstructs wall pressure from conserved flow variables, and checks its integrated lift against the archive. The audit requires `shapely`. [Field pilot](artifacts/airfoil_tandem/windai-paper-method/field-pilot.json) Â· [Pressure lift audit](artifacts/airfoil_tandem/windai-paper-method/pressure-lift-audit.json)

### 3D wing tandem research

`run.py wing-3d --help` lists the research steps. They use nine spanwise stations, two surfaces and 33 chord points per surface. The PointNet encoder sees the complete surface and train-calibrated deviations that expose much smaller profile changes. The inverse network proposes bounded changes in camber and thickness on a supplied spanwise planform. Its training loss passes through a frozen forward network. A separate evaluation compares inverse training with proposal-time gradient refinement and a supervised inverse.

The [source registry](integrations/wing_3d_sources.json) records the published methods, origin and availability of the labels. The ingestor keeps OptiWing3D, SuperWing and BlendedNet++ separate. OptiWing3D can train with lift and sample-aligned pressure. SuperWing supplies RANS wing total drag. BlendedNet++ supplies a supplemental set of subsonic BWB planform variables and coefficients. Metadata-only papers provide method references. VSPAERO's `cdiw` estimates induced drag, with its own solver, reference quantities, mesh and wake convention.

Run from the research code root using the existing CUDA environment. Use a new output folder for each experiment.

```powershell
$python = '../../work/airfoil_tandem/env/Scripts/python.exe'
$wing = '../../work/airfoil_tandem/wing_3d'
$native = '../../work/airfoil_tandem/wing_tandem_bridge'
& $python run.py wing-3d native-archive --output $native
& $python run.py wing-3d train --data "$native/a71_fixed_alpha.npz" `
  --provenance "$native/a71_fixed_alpha.json" --output "$wing/fixed-alpha-repeat" `
  --solver-scope "A-71 isolated VSPAERO wing, fixed alpha, induced drag"
& $python run.py wing-3d replay --model "$wing/fixed-alpha-repeat" `
  --data "$native/fixed_alpha_spanwise_01/a71_spanwise_heldout_fixed_alpha.npz" `
  --provenance "$native/fixed_alpha_spanwise_01/a71_spanwise_heldout_fixed_alpha.json" `
  --output "$wing/fixed-alpha-repeat/fresh-spanwise.json"
```

Use `--matched-lift` on a direct target-lift archive. Its solved angle is an output. Use `--include-pressure` when an archive supplies aligned surface pressure, or `--encoder-from` to compare external encoder transfer with a fresh initialization. Geometry groups stay together across training, validation and test. Saved PointNet scores on inverse proposals are surrogate evidence. Fresh VSPAERO replays test predictions on solved wings in the same solver convention. Full-aircraft verification and benchmark acceptance remain separate.

### Continuous 3D wing optimization

From this folder, use `.\Run-WingSearch.ps1 -Action Status` to read the local search status. The same script supports `Start`, `Pause` and `Resume`. Pause stops new native launches and lets active solves reach their checkpoints. The Windows task has no execution time limit and resumes after Windows sign-in. The 3D worker admits one coarse case and up to two fine cases concurrently, with one solver thread per case. Admission checks the 48 GB physical-memory ceiling, including startup headroom. The separate legacy airfoil worker has its own controller and checkpoint.

The continuous search freezes its starting reference receipts and compares induced drag at each of the three matched lift points. A lower coefficient at a different lift or from a different solver requires a separate comparison. Every twelve finished trials, the worker tests for stagnation against its saved results. It also runs a compatibility audit after approximately ten minutes at a solver boundary. The audit verifies that gradients reach the inverse, that PointNet stays frozen, and that recent physical results support its predicted ranking. Outside its calibrated shape range, the search uses direct VSPAERO proposals. A stall changes the search radius while keeping the solver and reference thresholds fixed.

The running worker saves its queue in SQLite and the latest findings in `work/airfoil_tandem/wing_3d/continuous/status.json`. Passing the coarse drag screen dispatches fine verification in the background, so the coarse search can continue. Fine verification brackets lift with independently checkpointed angles, tests 19Ã—49 and 25Ã—65 under the adopted strict 1% pairwise drag limit, and reuses completed angles when retried. Those isolated-wing results support research screening. The complete-aircraft requirements and matched external total-drag comparisons use separate evidence.

Every six completed coarse cases, the worker can send a compact set of bounded candidates to the local Ollama Qwen model. Qwen's validated choice can prioritize one unused proposal. VSPAERO scores that choice through the same solver path as every other candidate. The coarse lane continues while Qwen responds, and the receipt records the proposal and model response separately from solver evidence.

### Qwen GRPO training

The aircraft policy smoke tests in `ps/learning.py` use NumPy REINFORCE. The Ollama integrations serve a fixed Qwen model for review and candidate prioritization. Use `python -m qwen_rl` for the separate Qwen GRPO training workflow. It trains LoRA on synthetic engineering decision tasks with local deterministic verification.

- The native 4070 profile uses bfloat16 NF4 QLoRA, gradient checkpointing, SDPA and seven attention/MLP projections. The CUDA smoke profile uses dense bfloat16 LoRA on Qwen3-0.6B with a four-response training batch. Use `--per-device-train-batch-size 1 --gradient-accumulation-steps 4` to run the same four-response rollout budget with one response per training pass.
- The Linux/WSL profile uses TRL's vLLM rollout engine with per-step policy synchronization. Separate-GPU server mode is available through `backend: vllm-server` and a loopback server URL. vLLM batches independent requests. Text Qwen3 can also use `--attention flash_attention_2 --padding-free-policy-scoring` with a compatible FlashAttention-2 installation. Packed policy scoring resets each sequence's positions and gives the kernel explicit cumulative lengths to isolate each completion from other rows.
- The sampler gives more of the next rollout budget to prompts with mixed verified outcomes, while reserving capacity to check unseen and previously saturated prompts. Whole prompt groups stay adjacent, including when TRL repeats a block for another optimizer iteration. Held-out prompts remain excluded.
- Exact rewards run in a persistent deadline-bound process pool. The local Qwen teacher can select a failure family from reward logs and attempt tasks generated for that family. A separate deterministic verifier checks each teacher answer.

Use the [profiles](configs/qwen_rl.yaml) for the model, batch sizes, completion budget, LoRA settings and sampler. Install dependencies into a dedicated training environment with a compatible GPU PyTorch build. Use [native requirements](requirements-qwen-rl.txt) or [Linux/WSL vLLM requirements](requirements-qwen-vllm.txt). Model weights are read from the selected local snapshot by default.

On Ubuntu/WSL, install a C/C++ toolchain and Python headers (for example, `gcc g++ python3-dev`) for Triton compilation. Use the WSL paths for the model and output when launching vLLM.

```powershell
# From Pristine_Skies_Research, with the training Python environment active.
python -m qwen_rl smoke --model <local-Qwen3-0.6B-snapshot> --output <new-smoke-dir>
python -m qwen_rl train --profile qwen4b --model <local-Qwen3-4B-snapshot> --output <new-training-dir>
python -m qwen_rl teacher --rewards <run-dir>/rewards.jsonl --output <new-teacher-dir>
```

```bash
# Linux or WSL with the vLLM training environment active.
python -m qwen_rl smoke --profile vllm-smoke --model <local-Qwen3-0.6B-snapshot> --output <new-smoke-dir>
```

`rollout_metrics.jsonl` records completion tokens, rollout seconds and vLLM policy-sync time. `rewards.jsonl` records exact labels and failure families. `run_report.json` reports throughput, peak allocated CUDA memory and the optimizer result. The smoke profile checks that gradients reach the LoRA adapters and change their weights. For a comparison at the same sampling budget and seed, use `--curriculum uniform` as a control. These results measure synthetic decisions. Physical aircraft acceptance still follows the engineering pipeline.

### Running the search lanes together

`Run-AirfoilSearch.ps1`, `Run-WingSearch.ps1`, `Run-StructuralTraining.ps1`, and `Run-Campaign.ps1` are independent local controls. The airfoil search supports a target of up to 48 solver threads across concurrent candidates. The 3D lane keeps its own coarse and fine verification slots. Airfoil resource settings live in `../../work/airfoil_tandem/continuous/worker-resources.json`. An atomic change to `workers` takes effect without a restart. Solver threads, launch priority, and processor affinity take effect after the current worker drains and resumes. The optional `processor_class: performance` profile uses the Windows performance-core class when the worker can identify both classes in its processor group. Its subprocesses inherit that affinity.

The airfoil lane reserves host memory for each new native case and for concurrent Qwen requests. It pauses new submissions when the shared 48 GB physical-memory budget has insufficient headroom. Ollama advice uses an executor alongside the native pool. The standard and abliterated advisers can both review the same evidence asynchronously. The designated primary alternates by generation and the search checks their cited values before accepting advice.

An infrastructure timeout leaves a failed solver receipt. Retrying the same geometry can reuse verified native cases, and the 240-second process watchdog leaves the numerical acceptance gates intact. Compare worker settings using matched candidates per minute, error rates, and whole-system resource use. A larger slot target alone cannot establish higher throughput.

### Expanded A-71 airfoil search

`Run-AirfoilShapeSearch.ps1` adds a separate continuous VSPAERO search at the A-71 interior wing station. It keeps fore and aft camber and adds smooth mid-chord camber and reflex controls, each bounded at Â±0.002 times chord. The reflex control shifts the front and rear portions in opposite directions. The shape code holds thickness, root and tip sections, and wing planform fixed. Zero added offsets reproduce the original two-control shape. The old run keeps its own checkpoint and score history. The expanded run saves its queue, native receipts and status in `../../work/airfoil_tandem/shape_search`.

The expanded search uses the same solver contract and reference at Mach 0.78 and matched lift coefficients 0.30, 0.35 and 0.40. Section-11 is the lowest-drag measured geometry among the 49 training shapes replayed under those conditions. Pitching moment is checked against the original A-71 wing with the same 0.005 preference. The status reports the strongest drag result and the strongest eligible pitch trade-off separately. A matched coarse result is evidence of isolated-wing induced drag. Further mesh, wake, trim and full-aircraft checks govern acceptance.

Run the geometry smoke check from this folder. It tests that the added camber preserves thickness and recovers the original section when both new controls are zero.

```powershell
& '../../work/airfoil_tandem/env/Scripts/python.exe' -B -m unittest discover -s tests -p 'test_airfoil_shape_geometry.py'
```

The local Windows task can continue after Codex closes. Use `Start` for a fresh state, `Status` to inspect it, `Pause` to drain active solves, and `Resume` to pick up its checkpoint.

```powershell
.\Run-AirfoilShapeSearch.ps1 -Action Status
.\Run-AirfoilShapeSearch.ps1 -Action Start
```

The two airfoil workers share 40 slots for one-thread native solves. The normal allocation reserves 32 for the original search and up to 8 for the expanded search. The expanded worker starts solves when the original lane leaves slots available. A legacy target of 40 leaves the expanded worker waiting. The separate 3D wing worker retains its own coarse and fine verification queues. The GitHub progress snapshot publishes the expanded lane's compact status when available. Native archives and its SQLite checkpoint are kept in the local run directory.

### Continuous Qwen structural training

`Run-StructuralTraining.ps1` controls a local Windows Task Scheduler job. It starts in the current Windows account, can continue after Codex closes, and resumes at sign-in while its control is set to run.

```powershell
.\Run-StructuralTraining.ps1 -Action Start
.\Run-StructuralTraining.ps1 -Action Status
.\Run-StructuralTraining.ps1 -Action Pause
.\Run-StructuralTraining.ps1 -Action Resume
.\Run-StructuralTraining.ps1 -Action Stop
```

The worker uses the pinned local Qwen3-0.6B snapshot. It trains a bfloat16 LoRA adapter with exact beam-grid rewards. Its working checkpoint carries weights and optimizer state into the next round. A separate champion checkpoint advances only if performance improves on the same frozen validation set while retaining feasible and minimum-mass design proposals. Model proposals retain their analytical feasibility and mass-regret labels in the saved receipts.

Place each fully validated dataset release in its own directory under `../../work/pavana_sustainable_structures`. A release directory needs `structures.parquet`, `manifest.json`, and `verification.json`. Rename a completed directory into place on the same volume to expose the three files together. The next training round checks the release hash, license, verification receipt, and supported method. It mixes new records with earlier cases and excludes held-out span bands and their guard intervals. Existing benchmark cases remain pinned.

Each completed round writes `run_report.json`, `heldout_predictions.json`, `optimized_examples.json`, and a model adapter under `../../work/qwen_rl_runtime/structural_continuous/runs`. `status.json` records the live process and checkpoint pointers. The task shares the GPU with existing workloads and guards total host memory at 48 GiB. Structural labels are analytical beam-screening results. Aircraft acceptance and Ollama's installed review models use their existing workflows.

### Environmental reference reporting

`environmental-report` writes a readable table and a JSON evidence file in `artifacts/environmental/`. It joins the reference aircraft to FAA airport-planning rows by ICAO type and matches engine emissions and certified noise by their declared engine and configuration. It reports modeled direct combustion COâ‚‚, reference-cycle LTO NOx, and available three-point certification noise. The input bundle also records NASA ERA research goals and the Kaggle structural import-fixture audit. A-71 environmental fields stay open until candidate-bound evidence is available.

The command runs offline with the pinned `data/environmental_reference_inputs.json`, preserves the controlling benchmark identity and makes zero native solver calls. Each figure retains its evidence type and source locator. [Aircraft characteristics](https://www.faa.gov/airports/engineering/aircraft_char_database) Â· [ICAO CAEP reference data](https://www.icao.int/environmental-protection/databases) Â· [NASA ERA](https://data.nasa.gov/dataset/environmentally-responsible-aviation-project)

### PAVANA external research replay

The [December 1 research update](../../work/pavana_expansion_2026-12-01/PAVANA_Research_Update.md) documents the sourced SQLite corpus, AeroGen data-quality screens, and the equal-budget optimizer replay. The replay uses publisher-modeled sizing missions. Its saved policy and reference models are research artifacts outside the A-71 worker queue.

### Master research campaign

Use `& "$psResearch/Run-Campaign.ps1" STATUS` to inspect the local research queue. The [campaign runbook](artifacts/master_campaign/README.md) covers control commands, schoolwork throttling, versioned evidence, and the forward, inverse and geometry experiments.

### Local Qwen aircraft reviews

`evaluate`, `pilot` and `targeted` request advisory reviews of their saved records after releasing the native solver lock. `review-run` reads a committed aircraft evaluation with no new solver calls. Each response has its own receipt under `artifacts/qwen_reviews/`. Failed reviews get a retryable receipt. The same `review-run` command retries them by ID. Use `--baseline-run-id` to select a saved comparison explicitly. PAVANA can also select a unique named baseline from the same family, solver and mission. Use `--no-qwen` for an aircraft invocation without an automatic review.

The reviewer sends compact records to the local Windows Ollama service at `127.0.0.1:11434`. Unpublished inputs stay local. The default model is `qwen3:4b-instruct-2507-q4_K_M`. The alternate is `huihui_ai/qwen3-abliterated:4b-instruct-2507-q4_K_M`. Set `default_model` in `configs/qwen_review.json` to change the default. The `--qwen-model` flag overrides it for one command. If Ollama is stopped, the existing [local launcher](../../work/ollama_setup_2026-12-01/Start-LocalOllama.ps1) starts it again.

```powershell
& "$psResearch/Run.ps1" review-run --run-id 3540af15c566478b7179
& "$psResearch/Run.ps1" review-run --run-id 3540af15c566478b7179 --qwen-model abliterated
& "$psResearch/Run.ps1" review-run --run-id 3540af15c566478b7179 --refresh-review
& "$psResearch/Run.ps1" review-run --run-id 9c20ce131366764e0787d
```

The last command uses the committed A-71 kink-v2 mesh diagnostic. Its adapter verifies the archive hashes and distinguishes target-specific trim from complete-aircraft acceptance.

PAVANA checks cruise lift, flight conditions, reference area, chord, solver and drag conventions before calculating a cruise drag change. A fuel-saving estimate requires verified feasibility for both candidates, a converged mission mass closure, comparable propulsion accounting and the same reference-mission protocol. Reviews contain a finding, exact source fields, missing evidence, and one proposed experiment with a decision rule. Model prose is advisory. The scorer, feasibility gate, mission integration and training code do not consume it.

### Fixed wing adviser policies

`python -m integrations.wing_advisor_synthetic_policy ultra --output path/to/ultra.json` asks Nemotron 3 Ultra to choose a fixed ranking strategy using a built-in invented exercise. Use `qwen` in place of `ultra` for the matched local policy. The hosted request contains the fixed exercise. Candidate geometry, solver results, mission data, and ranking inputs stay on this host.

The pinned wing-search worker accepts `--advisor-policy path/to/ultra.json` as an opt-in. It ranks eligible candidates locally and records the policy, eligible choices and selected candidate in a receipt. The firm benchmark and the existing numerical verification still apply.

`Run-WingSearch.ps1` starts the scheduled 3D worker with `--ultra-advisor`. It requests a new ranking rule every 30 minutes using only three built-in synthetic exercises. It checks the reported model identity and free-tier routing, stores the verified response hash in `work/airfoil_tandem/wing_3d/continuous/ultra-3d/`, and applies the rule to locally screened options. Hosted failures retry after five minutes. The local Qwen advisor can continue during a hosted outage, and the native worker can continue while either advisor is pending.

`python -m integrations.wing_advisor_replay --state path/to/wing_3d/continuous --ultra-policy path/to/ultra.json --qwen-policy path/to/qwen.json --output path/to/replay.json` replays the two rules on the same archived candidate groups. It reports full aircraft verification and isolated-wing screening separately per hour of timed native-run evidence. Add `--live-qwen --boards 12` for a paired comparison with the actual local Qwen adviser. Archived replay measures choices within an existing candidate pool.

Run the three paired synthetic fixtures with `python -B tests/check_qwen_live.py` from the research folder. The fixture checker compares both tags with identical prompts and generation settings and writes separate evidence under `artifacts/qwen_fixtures/`. A valid structured review can still contain an inference that requires engineering judgment.

`--params path.json` supplies bounded geometry overrides for `evaluate`. For example `{"span_m":40,"tip_twist_deg":-1.5}`. Use `--mission` and `--config` to select JSON configurations. Use a new `--name` after changing pilot inputs or code. `targeted --family PS-RL-B00 --parent path.json` requires a verified feasible parent, so none of the initial results qualifies. Geometry sensitivity currently evaluates geometry only. Native performance sensitivity needs explicit additional runs and sufficient numerical validity.

The pilot defaults to six baselines plus 32 LHS variants per family, 198 records total. Only two LHS variants in each of B00/B01 receive native trim attempts. B02/B03/B04 baseline solves are interacting lifting-surface diagnostics at fixed controls. B05 aerodynamics is held. A record count is not a count of complete aircraft simulations.

## Budgets, checkpointing and storage

The newer research request requires a bounded pilot. Default budget is 900 seconds and 100 native aerodynamic analysis calls, with a 100-second per-analysis limit and two OpenMP threads. The pipeline stops launching new work when its budget is exhausted. A geometry/structural extraction already in progress can finish under its own bounded subprocess timeout. A 2 GiB free-disk reserve blocks new evaluations. Run one native worker at a time. The launcher uses an OS lock for research jobs. Keep the separately preserved legacy unlimited worker paused while research jobs run.

Every attempt has an immutable directory, generated script, solver console log, execution metadata, input hashes and structured result. Completed results use checksummed caches. Budget-held results can be retried. Pilot datasets are updated atomically after each candidate. Replay the same command with the same code and inputs to reuse completed evidence. Code or input changes require a new pilot name and produce new identities. The original raw native scripts remain the authoritative way to reproduce a specific old solver attempt. The initial run predates the final source snapshot, so its Python hash identifies the historical revision but is not an archived executable copy of that revision.

## Outputs

- `configs/mission.json` contains the controlling SI mission and provisional assumptions, version PS-MISSION-1.1. Version 1.0 from the original pilot is retained in `mission_v1.json` and the pilot plan.
- `configs/parameter_schemas.json` records bounds, units and defaults for each family.
- `configs/requirements.json` carries the inherited mandatory gate definitions across all six new families. Unknown acceptance criteria stay unresolved.
- `artifacts/baselines_v2/` contains the corrected native baseline models and mesh audits.
- `data/initial_corrected.json` and `.csv` contain the 198-row pilot with corrected wetted areas. `initial.json` retains original evidence.
- `data/sensitivity_v2.json` and `.csv` contain 180 OFAT geometry evaluations.
- `data/reference.json` contains the exact archived conventional reference replay and its failures.
- `data/mesh_check.json` contains the independent fixed-control three-mesh diagnostic.
- `artifacts/software_smoke/` contains policy weights, traces, seeds, direct comparisons and held-out evaluations. These are synthetic software tests.
- `artifacts/reports/initial_corrected.md` and `.json` summarize measured outcomes. `artifacts/figures/` contains the native geometry and diagnostic plots.
- `INVENTORY.md` documents tool availability, recovered inputs, unresolved criteria and implementation scope.

The first export sequence included a duplicate exported mesh in CompGeom. Original raw outputs are preserved. `ps.corrections.correct_dataset('initial')` reruns CompGeom on checksum-verified pure CAD, writes separate evidence and produces the corrected dataset. Original aerodynamic files are unaffected. Do not use original pilot wetted areas.

## Tests and setup

```powershell
Set-Location 'C:/Users/Monish/Documents/Codex/2026-11-07/hi/outputs/Pristine_Skies_Research'
& '../../work/ps_pipeline_env/Scripts/python.exe' -m unittest discover -s tests -v
```

Python 3.11.17, NumPy 2.2.6, Matplotlib 3.10.1 and CMA 4.4.0 are installed in the isolated environment. To move the package, create a Python 3.11 environment, install `requirements.txt`, and configure the project, legacy module and OpenVSP paths in `ps/core.py`. OpenVSP uses `vspscript.exe`, so a matching Python OpenVSP binding is unnecessary. The launcher path and legacy dependencies are installation-specific and documented. The legacy package and source aircraft project are required read-only dependencies.

## Interpretation

Fixed-size aerodynamics, converged mission sizing and operation of a fixed aircraft are separate comparisons. The main transport objective is burned block fuel per payload tonne-kilometre. No fixed L/D threshold replaces the mission. Taxi and destination trip burn enter the objective. Unburned alternate, hold and contingency reserves are carried in the sizing calculation. Unusable fuel enters OEW rather than usable reserves.

The exact archived reference has a repeatable conditional mission estimate but fails usable fuel capacity and has failed archived numerical refinement. The reconstructed B00 does not inherit its accepted coarse polar. There are no feasible physical training samples, no real-aircraft surrogate, no verified Pareto frontier and no established RL improvement. Missing capabilities are listed in the report, rather than replaced by synthetic aircraft performance.
