"""Continuous single-point airfoil drag minimisation with a GPU-trained neural surrogate.

Shape: a baseline airfoil plus 14 Hicks-Henne bumps (7 upper, 7 lower). Every candidate is
repaired so its enclosed area is at least the baseline's (thickness is scaled up if needed)
and, with --keep-thickness, so its maximum thickness is at least the baseline's. Each
candidate is solved by the common SU2 section pipeline at the stated Mach, Reynolds number
and lift coefficient. A pitching-moment floor (--cm-min) is enforced: a design only counts
as feasible if Cm >= cm_min. An ensemble of small networks trained on the GPU after every
generation ranks 40,000 trial shapes by predicted drag minus an uncertainty bonus and the
best, mutually distinct ones are solved next. Runs until a STOP file appears in --out.
"""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from . import section_lab as lab
from .run_twist import utc

DIMS = 2 * len(lab.BUMP_PEAKS)


def repair(base_upper, base_lower, x, keep_thickness):
    du, dl = lab.bumps(x)
    upper, lower = base_upper + du, base_lower + dl
    camber, thickness = 0.5 * (upper + lower), upper - lower
    inner = (lab.GRID > 0.01) & (lab.GRID < 0.97)
    if np.min(thickness[inner]) <= 5e-4 or np.min(thickness[1:-1]) <= 0:
        return None
    base = lab.geometry_facts(base_upper, base_lower)
    facts = lab.geometry_facts(upper, lower)
    scale = max(1.0, base["area"] / facts["area"], base["max_thickness"] / facts["max_thickness"] if keep_thickness else 1.0)
    if scale > 1.25:
        return None
    thickness = thickness * scale
    return camber + 0.5 * thickness, camber - 0.5 * thickness


def fit_predict(x, y, trial, device, members=6, epochs=400):
    """Ensemble mean and spread for each output column of y at the trial points."""
    xt = torch.tensor(x, dtype=torch.float32, device=device)
    mean, std = y.mean(0), y.std(0) + 1e-12
    yt = torch.tensor((y - mean) / std, dtype=torch.float32, device=device)
    tt = torch.tensor(trial, dtype=torch.float32, device=device)
    outputs = []
    for seed in range(members):
        torch.manual_seed(seed)
        net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 96), torch.nn.SiLU(), torch.nn.Linear(96, 96),
                                  torch.nn.SiLU(), torch.nn.Linear(96, y.shape[1])).to(device)
        optimiser = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-3)
        pick = torch.randint(0, len(xt), (len(xt),), device=device)  # bootstrap resample
        for _ in range(epochs):
            optimiser.zero_grad()
            loss = torch.nn.functional.mse_loss(net(xt[pick]), yt[pick])
            loss.backward()
            optimiser.step()
        with torch.no_grad():
            outputs.append(net(tt).cpu().numpy() * std + mean)
    outputs = np.array(outputs)
    return outputs.mean(0), outputs.std(0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline", type=Path, required=True, help="coordinate file of the starting airfoil")
    parser.add_argument("--name", required=True)
    parser.add_argument("--mach", type=float, required=True)
    parser.add_argument("--reynolds", type=float, required=True)
    parser.add_argument("--cl", type=float, required=True)
    parser.add_argument("--cm-min", type=float, default=None)
    parser.add_argument("--keep-thickness", action="store_true")
    parser.add_argument("--out", type=Path, required=True, help="lab folder (shared with section_lab)")
    parser.add_argument("--tools", type=Path, default=None)
    parser.add_argument("--solver", choices=("su2", "adflow"), default="su2")
    parser.add_argument("--level", type=int, default=2, help="ADflow mesh level: 2 about 18k cells, 1 about 74k, 0 about 297k")
    parser.add_argument("--ranks", type=int, default=2, help="MPI ranks per ADflow solve")
    parser.add_argument("--mesh-scale", type=float, default=0.7)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--timeout", type=int, default=2400)
    parser.add_argument("--bound", type=float, default=0.010, help="largest bump height over chord")
    args = parser.parse_args(argv)
    empty = args.out / "no-airfoils"
    empty.mkdir(parents=True, exist_ok=True)
    conditions_file = args.out / f"opt-{args.name}-condition.json"
    condition = {"name": f"opt-{args.name}", "mach": args.mach, "reynolds": args.reynolds, "target_cl": args.cl}
    conditions_file.write_text(json.dumps([condition]))
    if args.solver == "su2":
        _, _, register, solve, db, lock = lab.build(SimpleNamespace(
            airfoils=empty, conditions=conditions_file, out=args.out, tools=args.tools, mesh_scale=args.mesh_scale,
            timeout=args.timeout))
    base_upper, base_lower = lab.normalise(lab.parse_coordinates(args.baseline.read_text(errors="replace")))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(7)
    log = args.out / f"opt-{args.name}-trials.jsonl"
    xs, ys = [], []
    if log.is_file():
        for line in log.read_text().splitlines():
            row = json.loads(line)
            if row.get("cd") is not None:
                xs.append(row["x"]), ys.append([row["cd"], row["cm"]])

    def wsl_path(path):
        path = Path(path).resolve()
        return "/mnt/" + path.drive[0].lower() + path.as_posix()[2:]

    def evaluate_adflow(x):
        """Second solver: ADflow in WSL through ~/pavana-xcheck/run_airfoil.sh (sharp trailing edges opened 0.1% chord)."""
        import subprocess
        shape = repair(base_upper, base_lower, x, args.keep_thickness)
        if shape is None:
            return None
        tag = hashlib.sha1(np.round(np.r_[shape[0], shape[1]], 8).tobytes()).hexdigest()[:12]
        folder = args.out / "adflow-cases"
        folder.mkdir(exist_ok=True)
        coords, result = folder / f"{tag}.dat", folder / f"{tag}-L{args.level}.json"
        if not result.is_file():
            points = np.r_[np.c_[lab.GRID[::-1], shape[0][::-1]], np.c_[lab.GRID[1:], shape[1][1:]]]
            coords.write_text(f"opt-{args.name}--{tag}\n" + "\n".join(f"{a:.8f} {b:.8f}" for a, b in points) + "\n")
            command = (f"NP={args.ranks} nice -n 19 ~/pavana-xcheck/run_airfoil.sh {wsl_path(coords)} --mach {args.mach}"
                       f" --reynolds {args.reynolds} --cl {args.cl} --level {args.level} --out {wsl_path(result)}")
            try:
                subprocess.run(["wsl", "-d", "Ubuntu-24.04", "--", "bash", "-lc", command], timeout=args.timeout,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except subprocess.TimeoutExpired:
                pass
        facts = lab.geometry_facts(*shape)
        row = {"x": np.round(x, 6).tolist(), "name": f"opt-{args.name}--{tag}", "status": "solver_incomplete", "cd": None,
               "cm": None, "alpha": None, "area": facts["area"], "max_thickness": facts["max_thickness"], "utc": utc()}
        if result.is_file():
            data = json.loads(result.read_text())
            if data.get("converged") and abs(data["cl"] - args.cl) < 2e-4:
                row.update(status="adflow_converged", cd=data["cd"], cm=data["cm"], alpha=data["alpha_deg"])
        return row

    def evaluate(x):
        if args.solver == "adflow":
            return evaluate_adflow(x)
        shape = repair(base_upper, base_lower, x, args.keep_thickness)
        if shape is None:
            return None
        tag = hashlib.sha1(np.round(np.r_[shape[0], shape[1]], 8).tobytes()).hexdigest()[:12]
        candidate = register(f"opt-{args.name}--{tag}", *shape, parent=args.baseline.stem,
                             amplitudes=np.round(x, 6).tolist())
        solve((candidate, condition))
        with lock:
            row = db.execute("SELECT status, cd, cm, alpha FROM cases WHERE sha=? AND mach=? AND reynolds=? AND target_cl=?"
                             " AND mesh_scale=?", (candidate["section_sha256"], args.mach, args.reynolds, args.cl,
                                                   args.mesh_scale)).fetchone()
        facts = lab.geometry_facts(*shape)
        status, cd, cm, alpha = row if row else ("missing", None, None, None)
        if cd is None:  # no exact lift match: interpolate between the two converged solves that bracket the target
            with lock:
                probes = db.execute("SELECT cl, cd, cm, alpha FROM solves WHERE sha=? AND mach=? AND reynolds=? AND"
                                    " mesh_scale=? ORDER BY cl", (candidate["section_sha256"], args.mach,
                                                                  args.reynolds, args.mesh_scale)).fetchall()
            below = [p for p in probes if p[0] <= args.cl and args.cl - p[0] < 0.08]
            above = [p for p in probes if p[0] > args.cl and p[0] - args.cl < 0.08]
            if below and above:
                a, b = below[-1], above[0]
                f = (args.cl - a[0]) / (b[0] - a[0])
                cd, cm, alpha = (a[i] + f * (b[i] - a[i]) for i in (1, 2, 3))
                status = "interpolated_between_solves"
        if cm is not None:
            cm = -cm  # SU2 reports nose-down as positive here; store the usual nose-up-positive convention
        return {"x": np.round(x, 6).tolist(), "name": candidate["candidate"], "status": status,
                "cd": cd, "cm": cm, "alpha": alpha,
                "area": facts["area"], "max_thickness": facts["max_thickness"], "utc": utc()}

    def penalised(cd, cm):
        if args.cm_min is None:
            return cd
        return cd + 0.3 * np.maximum(0.0, args.cm_min - cm)

    def run_batch(batch, pool):
        for result in pool.map(evaluate, batch):
            if result is None:
                continue
            with log.open("a") as handle:
                handle.write(json.dumps(result) + "\n")
            if result["cd"] is not None:
                xs.append(result["x"]), ys.append([result["cd"], result["cm"]])

    with ThreadPoolExecutor(args.workers) as pool:
        if not xs:
            first = [np.zeros(DIMS)] + [rng.uniform(-1, 1, DIMS) * args.bound * 0.35 for _ in range(2 * args.workers - 1)]
            run_batch(first, pool)
        generation = 0
        while not (args.out / "STOP").exists() and not (args.out / f"STOP-{args.name}").exists():
            generation += 1
            x, y = np.array(xs), np.array(ys)
            score = penalised(y[:, 0], y[:, 1])
            feasible = np.ones(len(y), bool) if args.cm_min is None else y[:, 1] >= args.cm_min
            order = np.argsort(score)
            best = x[order[0]]
            report = {"generation": generation, "solved": len(x), "baseline_cd": float(y[0, 0]) if len(y) else None}
            if feasible.any():
                i = np.flatnonzero(feasible)[np.argmin(y[feasible, 0])]
                report.update(best_feasible_cd=float(y[i, 0]), best_feasible_cm=float(y[i, 1]), best_x=x[i].tolist())
            (args.out / f"opt-{args.name}-status.json").write_text(json.dumps(report, indent=1))
            print(utc(), json.dumps({k: v for k, v in report.items() if k != "best_x"}), flush=True)
            elite = x[order[:max(3, len(x) // 10)]]
            trial = np.vstack([elite[rng.integers(len(elite), size=12000)] + rng.normal(0, s, (12000, DIMS)) * args.bound
                               for s in (0.05, 0.15, 0.4)] + [rng.uniform(-1, 1, (4000, DIMS)) * args.bound])
            trial = np.clip(trial, -args.bound, args.bound)
            mean, spread = fit_predict(x / args.bound, y, trial / args.bound, device)
            acquisition = penalised(mean[:, 0] - 1.0 * spread[:, 0], mean[:, 1])
            batch = []
            for i in np.argsort(acquisition):
                if all(np.linalg.norm(trial[i] - other) > 0.04 * args.bound * np.sqrt(DIMS) for other in batch):
                    batch.append(trial[i])
                if len(batch) == args.workers - 1:
                    break
            batch.append(np.clip(best + rng.normal(0, 0.03, DIMS) * args.bound, -args.bound, args.bound))
            run_batch(batch, pool)


if __name__ == "__main__":
    raise SystemExit(main())
