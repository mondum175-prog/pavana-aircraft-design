# Recovered project and capability inventory

Inspection covered the workspace and parent instructions, original handoff/model project, calculator, audited aircraft table, native scripts, previous optimization campaign and verification adapters. Original inputs and the previous project were used as read-only references. New artifacts live under this research package. The earlier unlimited worker was checkpointed before taking the native solver for this bounded study.

| Item | Recovered evidence and use |
|---|---|
| Original project | `C:/Users/Monish/Documents/Codex/2026-10-22/files-pasted-by-the-user-you/outputs/Pristine_Skies_MkII_Development_2026-10-22` |
| Model identities | Historical MkII A/B/C source models and prior campaign identities retained. New six-family models use PS-RL-B00 through B05. B00 reconstructs the A wing planform, with newly parameterized body/tails, so it is a distinct model. |
| Calculator | `00_Original_Inputs/calculator_geometry-model.js`, Balanced Wing Regression v1. Its conventional-aircraft relationships are comparison context only. |
| Aircraft table | `02_Data_and_Sources/aircraft_data_audited_30.csv`, 30 conventional aircraft. Approximate hourly fuel values and derived L/D are not independent physical labels. Approximate domain MTOW 48,501–1,268,000 lb, AR 7.527–11.327, L/D 15.4–17.78, slenderness 8.567–14.106. Excluded from RL rewards and unconventional rankings. |
| Mission and sizing | Existing legacy mission integration, component ledger, contained wing-box fitting, static beam sizing, fuel loading, evidence gates and field-length accounting adapters reused. |
| Airfoil | SC(2)-0412 coordinate file. Main-wing thickness studies scale its coordinates. Other components use four-series geometry. Viscous polars with suitable Reynolds/Mach support remain unavailable. |
| Native tools | Locally exercised OpenVSP 3.51.1 `vspscript.exe` and bundled `vspaero.exe` under `C:/Users/Monish/Downloads/OpenVSP-3.51.1-win64-Python3.13/OpenVSP-3.51.1-win64`. Executable hashes are recorded. |
| API probes | Native WING, FUSELAGE, POD, BODYOFREVOLUTION with BOR_FLOWTHROUGH, file airfoils, geometry export, CompGeom, VSPAERO and native section sampling exercised. The type name is BODYOFREVOLUTION, not BOR. |
| Python | Separate `work/ps_pipeline_env`, Python 3.11.17, NumPy 2.2.6, Matplotlib 3.10.1, CMA 4.4.0. The Halide project supplied an available Python executable only. Its chemistry physics and labels were not imported. Reproducible batches, checkpoints and failure retention inspired the workflow. |
| Compute | Inspected Intel i7-12700KF, 12 cores / 20 logical processors, 64 GiB installed RAM, RTX 4070 with 12,282 MiB reported VRAM. This workflow uses CPU native solves. No GPU acceleration is claimed. Peak process-tree RAM was not instrumented in the initial pilot. |
| Higher fidelity | No validated installed external CFD/FEA workflow or matched wind-tunnel/flight benchmark was established. OpenVSP FEA mesh support alone does not supply a validated structural analysis. |
| RL | New small NumPy continuous-action REINFORCE implementation and Gym-style reset/step interfaces. No Gymnasium/SB3 integration or production physical training adapter is claimed. |

## Controlling assumptions and unresolved inputs

| Input or requirement | Current choice | Status / sensitivity / next evidence |
|---|---|---|
| Payload | 180 × (80 kg passenger + 20 kg baggage), no extra payload | Established 18,000 kg total. Passenger/baggage split is provisional. Configured 70–100 kg passenger and 15–30 kg baggage sensitivities are not nominal-mission optimization variables. |
| Cruise and range | 5,556,000 m, Mach .78, altitude 10,668 m | Common fixed mission. ISA troposphere and SI internal units. |
| Fuel objective | Taxi plus destination trip, ≤18,000 kg provisionally | Alternate/hold/contingency carried but excluded when unburned. Fuel per payload-distance reported only when mission calculation exists. |
| Propulsion | TSFC 1.7e-5 kg/(N s), provisional 75 kN installed cruise thrust | Study assumptions. TSFC range 1.5e-5–2.0e-5. Validated thrust/fuel/operating-limit maps absent. |
| Structure | Aluminum 2780 kg/m³, E 73.1 GPa, normal/shear screens 300/100 MPa, ultimate factor 1.5 | Preliminary static main-wing beam. Complete wing/body/brace/joints, gust/manoeuvre/landing/pressure cases and material allowables unresolved. No brace mass benefit is silently credited. |
| Wing box | Local native section envelopes, 10 mm clearance, explicit skin/web thickness | Original fixed 0.078c or 0.0728c shortcuts are not used. Finite sampling and interpolated loft containment remain limitations. |
| Tank fractions | Systems displacement .10, unusable liquid .05, expansion .03, fuel density 800 kg/m³ | Provisional local wing-box volumes, no unexplained center tank. Density sensitivity 775–840 kg/m³. Full tank packaging and partial-fill centroids unverified. |
| Complete mass/CG | B00 uses an explicitly provisional scaled historical nonwing ledger when a polar is available | B01–B05 full nonwing ledgers unavailable. Design CG reference is a moment-reference input, not a computed loading envelope. Native geometric data and these assumptions are kept separate. |
| Baseline airport | Sea level, ISA, dry paved, level, zero wind | Common across all architectures. Wet and 1,524 m pressure altitude / ISA+20 K are separate unevaluated sensitivity cases. |
| Takeoff | ≤2,000 m at closed mission takeoff mass | Existing adapter uses maximum of OEI accelerate-go, 1.15 AEO distance to 35 ft, and accelerate-stop. Includes declared reject allowance; no clearway/stopway credit. Engine-failure trajectories, V-speeds and brake/tire limits missing. |
| Landing | ≤1,800 m required field at declared MLW | 50-ft-to-stop distance divided by .60 in the provisional adapter. MLW remains null pending structural/operational substantiation. Computed mission arrival mass does not declare MLW. |
| Service life | 30 years, 60,000 cycles, 90,000 hours | Separate objectives. Fatigue spectrum, scatter factors, damage tolerance, detectable flaw size and inspection interval evidence missing. |
| Geometry span | ≤42 m unfolded | Native physical bounds are recorded separately from nominal span. Thickness/dihedral can make physical extent differ. Cabin, egress, gear and engine integration unresolved. |
| Trim/stability | Alpha −4° to 10°, stabilator −6° to 6°, CL and Cm residual screens .001 | Numerical diagnostic limits. Configuration-specific static margin, dynamic stability, stall recovery and control authority requirements remain unresolved. |
| Numerical validity | Legacy wake-history screens, three mesh levels, provisional 1% drag change screen | Refinement fails the diagnostic screen. Accepted history does not imply grid convergence. Adopted uncertainty tolerances and independent physical validation missing. |
| B05 method | Native body-of-revolution geometry and raw mesh generated | Ring circulation, internal flow, wake and solver domain unverified. No ring aerodynamic performance or mission claim. |

## Fidelity and limitations

Geometry screens generate native CAD and triangulated surfaces. Raw STL topology audits count welded boundary/nonmanifold edges and components. They do not resolve overlapping solids into structural connections. Controls for unconventional families, fuel tank solids, complete cabin layout, gear and pylons are not yet parameterized. Airfoil/material alternatives and all proposed targeted experiment types are not implemented.

VSPAERO diagnostics solve interacting thin lifting surfaces. They omit body and propulsion moments. Potential-flow results cannot establish stall, maximum lift, separated flow, transonic shocks or validated viscous drag. OpenVSP fully turbulent parasite build-up is available when a supported trimmed polar succeeds, with an explicitly provisional 5% junction allowance applied once. No extra trim drag is added to a solved trimmed configuration. Reynolds number is recorded but does not make inviscid lift viscous.

The scheduling software fixture uses two symmetric tank groups and one delayed pump. Equipment mass is included at the dry-CG reference, with explicit power cost. It checks both pre-burn and post-burn trim/CG response. The eight-step cruise fixture is not a physical 3,000-nmi flight. A real scheduling adapter still needs a validated fixed aircraft, tank graph, pump map, feed sequence and phase-dependent performance map.

A complete physically validated end-to-end run remains blocked. Numerical replay of an archived conventional polar demonstrates repeatability, not independent validation. There are no verified feasible designs, no adopted feasible fuel reference and no meaningful aircraft RL training data. These deficiencies are intentionally not replaced by proxy L/D targets or fabricated CFD/FEA results.

Method references are the [NASA VSPAERO overview](https://www.nasa.gov/reference/openvsp-vspaero-basics/) and [NASA body-of-revolution geometry documentation](https://www.nasa.gov/reference/openvsp-bodies-of-revolution/). The preserved operational adapter identifies its regulation references and labels its accounting conventions as a conceptual study rather than a complete compliance method. Official published takeoff-distance wording is available in [14 CFR 25.113, 2024 edition](https://www.govinfo.gov/content/pkg/CFR-2024-title14-vol1/pdf/CFR-2024-title14-vol1-sec25-113.pdf). Applicability and the full operating/certification basis remain unverified.
