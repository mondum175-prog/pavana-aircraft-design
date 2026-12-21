# A-71 pitching-moment campaign

## Run locally

From Pristine_Skies_Research in PowerShell, invoke **.\Run-PitchingMomentCampaign.ps1 -Action Status** to read the live state. **-Action Check** resolves the original solver hooks and verifies pins without launching solvers. **-Action Resume** validates the installation, enables the local scheduled task and resumes the committed queue. **-Action Pause** stops new admissions, drains the current attempts and then preserves the paused queue. Task Scheduler resumes authorized work at Windows sign-in. The existing full-aircraft fleet and A-71 dispatcher retain their own controls.

The campaign owns 10 research assignments and 30 production slots. It fills available CPU threads with single-thread wing and viscous solves, reserves two threads for each live full-aircraft solve, and leaves one thread for Windows. Eligible research receives the next openings and the production queue refills as slots clear. The controller enforces the 48 GB memory ceiling and the disk reserves on both the system drive and the registered Seagate. Campaign SQLite and case receipts are on the Seagate under Research/PAVANA-Pitching-20261208. Dashboard state and supervisor logs are local Research artifacts. The older airfoil launchers stay paused while this campaign has the solver pool.

## Evidence and benchmark

The approved [active policy](configs/pitching_moment.v2.json) records isolated-wing CMy at CL 0.30, 0.35 and 0.40 at Mach 0.78 as telemetry. Matched induced drag guides the search. The historical 0.005 cutoff and its previous verdicts are preserved in v1 and in the original receipts. The checkpoint records the policy migration without rewriting those receipts.

The drag reference is published SuperFoil VT/DD geometry 26246 from the Yang, Li, Zhang and Chen dataset. The campaign pins the versioned native receipt in the Seagate `literature` directory and evaluates the released section on the same isolated A-71 wing, Mach, mesh, wake, reference area and three directly matched lift points as its candidates. The author’s 2D total-drag coefficient is source context. Native induced-drag rankings use only matched VSPAERO points. The campaign stores comparisons separately and preserves pre-switch Section-11 receipts.

The controller verifies each native matched-point artifact and hashes its section geometry. A receipt-bound candidate can enter the native A-71 diagnostic lane on the installed wing, and a candidate with lower drag at all three lift points can enter independent SU2 replay with the published reference. Full-aircraft acceptance uses the unchanged benchmark evaluator. It requires candidate-specific trim about the aircraft center of gravity with absolute moment residual below 0.001 at applicable states, plus loading, stability, control authority and the other frozen benchmark requirements. A single full-CAD diagnostic point supplies evidence for its own condition.

The [provisional proposal](configs/pitching_moment_proposal.v1.json) records the archived sensitivity arm and the open aircraft reference conditions. The proposal review is in the Seagate research directory.

The research assignments hold the signed section alternatives and separate the reference, cruise, high-lift and refined-mesh work. Full-aircraft landing, CG and static margin, elevator effectiveness and total trim drag require registered candidate-specific inputs. A missing input appears as a blocker. A stalled or failed solver produces an incomplete receipt. Proposed phase-specific numerical aircraft envelopes still require an independent validation packet and explicit approval.

The native production solver uses measured historical checkpoints and fresh direct confirmations to search for lower induced drag. The repository's NumPy REINFORCE and Qwen RL fixtures remain separate from this aircraft search. See PITCHING_MOMENT_RESEARCH.md, study_summary.json, the sensitivity/Pareto charts and the audited trial ledger under the Seagate research directory.

## Monitoring

The Mk II Live Lab local monitor can read the current campaign status and peer-reviewed study snapshot on this computer. Its local API exposes a projected subset of the attempt data. Start local_monitor.py with Python from the Mk II Live Lab folder to serve the local panel. The public deployment has no access to the workstation files.

