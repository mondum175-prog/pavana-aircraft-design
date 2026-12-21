"""Write the run-review/ snapshot that goes to the private repository with every sync.

Small text files only: job states, optimizer trials, best design, mesh study, benchmark table and log tails,
so a reviewer without access to this PC can judge the runs.
"""
import argparse
import csv
import json
import shutil
import sqlite3
import subprocess
from pathlib import Path

from .run_twist import utc

CHAINS = {"benchmark and dataset (SU2)": r"lab\\run-lab", "ADflow optimizer": r"lab-opt-adflow\\run-opt",
          "SU2 mesh study, scale 0.5, 11 airfoils": r"lab-mesh05\\run", "SU2 mesh study, scale 0.3, RAE 2822": r"lab-mesh03\\run",
          "SU2 mesh study, coarse levels, RAE 2822": r"lab-meshcoarse\\run", "GitHub and Seagate sync": r"sync-loop",
          "watchdog": r"watchdog\.ps1", "paper screening": r"paper_scan"}


def shell(command):
    try:
        return subprocess.run(["powershell", "-NoProfile", "-Command", command], capture_output=True, text=True,
                              timeout=120).stdout.strip()
    except Exception as error:  # a status snapshot must never stop the sync
        return f"unavailable ({error})"


def tail(path, lines):
    path = Path(path)
    if not path.is_file():
        return ""
    return "\n".join(path.read_text(errors="replace").splitlines()[-lines:]) + "\n"


def rows(db_path, query):
    if not Path(db_path).is_file():
        return []
    db = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True, timeout=60)
    try:
        return db.execute(query).fetchall()
    finally:
        db.close()


def failed_runs(work, previous, limit=25):
    """Why each SU2 case without a result failed, with the tail of its last solver console."""
    import os
    found = []
    for folder in ("lab", "lab-mesh05", "lab-mesh03", "lab-meshcoarse"):
        base = work / folder / "a71-sections"
        if not base.is_dir():
            continue
        for entry in os.scandir(base):
            result = Path(entry.path) / "cruise" / "result.json"
            try:
                if not result.is_file():
                    continue
                data = json.loads(result.read_text())
            except (OSError, ValueError):
                continue
            if data.get("status") == "section_screen_met" or (data.get("updated_utc") or "") <= previous:
                continue
            found.append((data.get("updated_utc") or "", folder, data))
    found.sort(key=lambda item: item[0], reverse=True)
    reasons, text = {}, []
    for stamp, folder, data in found:
        probes = data.get("fixed_angle_probes") or []
        good = [p["history"] for p in probes if (p.get("history") or {}).get("steady_screen")]
        timed = sum(1 for p in probes if "time limit" in (p.get("blocker") or ""))
        target = data["condition"]["target_cl"]
        lifts = [h["cl"] for h in good]
        if data.get("status") == "mesh_rejected":
            reason = "mesh rejected"
        elif not probes:
            reason = "no solver probe ran"
        elif lifts and max(lifts) < target and len(lifts) >= 3 and max(lifts) - sorted(lifts)[-2] < 0.02:
            reason = "target lift above the section's maximum lift on this mesh"
        elif lifts and (min(lifts) > target or max(lifts) < target):
            reason = "probe budget spent before the target lift was bracketed (first angle guess too far off)"
        elif timed:
            reason = "solver probes hit the time limit"
        elif len(good) < len(probes) and not (lifts and min(lifts) <= target <= max(lifts)):
            reason = "probes did not pass the steady-convergence screen"
        else:
            reason = "target bracketed but lift not matched to tolerance within the probe budget"
        reasons[reason] = reasons.get(reason, 0) + 1
        if len(text) < limit:
            lines = [f"## {data.get('candidate')} | Mach {data['condition']['mach']} CL {target} | {folder} | {stamp}",
                     f"- status {data.get('status')}; reason: {reason}", f"- probes {len(probes)}, converged {len(good)}, timed out {timed}",
                     "- converged probes (alpha, CL, CD): " + ", ".join(f"({h['alpha_deg']:.2f}, {h['cl']:.4f}, {h['cd']:.5f})" for h in good)]
            console = Path(probes[-1]["path"]) / "console.log" if probes and probes[-1].get("path") else None
            if console and console.is_file():
                lines += ["", "```", tail(console, 50).rstrip(), "```"]
            text.append("\n".join(lines))
    head = [f"# SU2 runs without a result since {previous or 'the start'}", "", f"Total {len(found)}. By reason:"]
    head += [f"- {count}: {reason}" for reason, count in sorted(reasons.items(), key=lambda kv: -kv[1])]
    return "\n".join(head) + "\n\n" + "\n\n".join(text) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    args = parser.parse_args(argv)
    work, out = args.work, args.repo / "run-review"
    out.mkdir(exist_ok=True)
    previous = (out / "last-sync-utc.txt").read_text().strip() if (out / "last-sync-utc.txt").is_file() else ""

    # 1. status
    status = [f"# Run status, {utc()}", "", "## Jobs"]
    for label, pattern in CHAINS.items():
        count = shell("(Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match '" + pattern + "' -and $_.CommandLine -notmatch 'Get-CimInstance' -and "
                      "$_.Name -match 'cmd|powershell|python' } | Measure-Object).Count")
        status.append(f"- {label}: {'running' if count not in ('0', '') else 'not running (finished or stopped)'}")
    status += ["", "## Load",
               "- SU2_CFD processes: " + shell("(Get-Process SU2_CFD -ErrorAction SilentlyContinue | Measure-Object).Count"),
               "- ADflow solver processes in WSL: " + shell("wsl -d Ubuntu-24.04 -- bash -lc \"pgrep -fc 'run_airfoil.py.*stage solve'\""),
               "- CPU percent: " + shell("[math]::Round((Get-Counter '\\Processor Information(_Total)\\% Processor Utility' -SampleInterval 2).CounterSamples[0].CookedValue)"),
               "- GPU (utilisation %, memory MiB used): " + shell("nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits"),
               "- RAM GB in use: " + shell("$o=Get-CimInstance Win32_OperatingSystem; [math]::Round(($o.TotalVisibleMemorySize-$o.FreePhysicalMemory)/1MB,1)")]
    for drive in ("C:\\", "D:\\"):
        try:
            status.append(f"- free disk {drive} {shutil.disk_usage(drive).free / 1e9:.0f} GB")
        except OSError:
            status.append(f"- drive {drive} not available")
    watchdog = tail(work / "watchdog.log", 1).strip()
    status += ["", "## Watchdog", f"- last restart: {watchdog or 'none recorded'} (the log records what was restarted, not why)",
               "- solver throttle: below-normal priority on 16 of 20 CPU threads unless a FULL-SPEED file exists"]
    counts = rows(work / "lab" / "lab.sqlite3", "SELECT condition, status, COUNT(*) FROM cases GROUP BY 1, 2 ORDER BY 1, 2")
    status += ["", "## Benchmark and dataset cases in the main SU2 database (mesh scale 0.7)"]
    status += [f"- {c}: {s} {n}" for c, s, n in counts]
    status.append("- dataset shapes registered: " + str((rows(work / "lab" / "lab.sqlite3", "SELECT COUNT(*) FROM shapes") or [[0]])[0][0]))
    (out / "status.md").write_text("\n".join(status) + "\n", encoding="utf-8")

    # 2 and 3. optimizer files, best design and baseline
    opt = work / "lab-opt-adflow"
    for file in opt.glob("opt-*-status.json"):
        shutil.copy2(file, out / file.name)
    for file in opt.glob("opt-*-condition.json"):
        shutil.copy2(file, out / file.name)
    for file in opt.glob("opt-*-trials.jsonl"):
        (out / file.name).write_text(tail(file, 500))
    design = out / "designs"
    design.mkdir(exist_ok=True)
    for file in (args.repo / "tools" / "adflow-xcheck").glob("rae2822_final_L*.json"):
        shutil.copy2(file, design / f"baseline-{file.name}")
    shutil.copy2(args.repo / "benchmark" / "airfoils" / "uiuc-rae2822.dat", design / "baseline-rae2822.dat")
    trials = [json.loads(line) for file in opt.glob("opt-*-trials.jsonl") for line in file.read_text().splitlines() if line.strip()]
    solved = [t for t in trials if t.get("cd") is not None]
    feasible = [t for t in solved if t["cm"] >= -0.092]
    summary = {"utc": utc(), "trials": len(trials), "solved": len(solved), "feasible": len(feasible), "cm_floor": -0.092,
               "baseline_L2": next((t for t in solved if not any(t["x"])), None)}
    for old in design.glob("best-*"):
        old.unlink()
    if feasible:
        best = min(feasible, key=lambda t: t["cd"])
        summary["best_feasible"] = best
        tag = best["name"].split("--")[-1]
        for file in (opt / "adflow-cases").glob(f"{tag}*"):
            if file.is_file():
                shutil.copy2(file, design / f"best-{file.name}")
    for file in (work / "confirm").glob("*.json") if (work / "confirm").is_dir() else []:
        shutil.copy2(file, design / f"confirm-{file.name}")
    (design / "summary.json").write_text(json.dumps(summary, indent=1))

    # 4. mesh study, both solvers
    with (out / "mesh-study-rae2822.csv").open("w", newline="") as handle:
        table = csv.writer(handle)
        table.writerow(["solver", "condition", "mach", "reynolds", "target_cl", "mesh", "cells", "status", "cd", "cm_nose_up_positive", "alpha"])
        for folder in ("lab-meshcoarse", "lab", "lab-mesh05", "lab-mesh03"):
            for r in rows(work / folder / "lab.sqlite3", "SELECT k.condition, k.mach, k.reynolds, k.target_cl, k.mesh_scale, k.cells,"
                          " k.status, k.cd, -k.cm, k.alpha FROM cases k JOIN shapes s ON s.sha=k.sha WHERE s.name='uiuc-rae2822'"):
                table.writerow(["SU2", r[0], r[1], r[2], r[3], f"scale {r[4]}", *r[5:]])
        for file in sorted((args.repo / "tools" / "adflow-xcheck").glob("rae2822_final_L*.json")):
            d = json.loads(file.read_text())
            table.writerow(["ADflow", "adodg-case2-rae2822", 0.734, 6.5e6, 0.824, file.stem[-2:], d.get("cells"),
                            "converged" if d.get("converged") else "not converged", d.get("cd"), d.get("cm"), d.get("alpha_deg")])

    # 5. benchmark table
    failures = []
    with (out / "benchmark.csv").open("w", newline="") as handle:
        table = csv.writer(handle)
        table.writerow(["airfoil", "max_thickness", "condition", "mach", "reynolds", "target_cl", "mesh_scale", "cells", "cd",
                        "cm_nose_up_positive", "alpha", "status", "utc"])
        for folder in ("lab", "lab-mesh05", "lab-mesh03", "lab-meshcoarse"):
            for r in rows(work / folder / "lab.sqlite3", "SELECT s.name, s.max_thickness, k.condition, k.mach, k.reynolds, k.target_cl,"
                          " k.mesh_scale, k.cells, k.cd, -k.cm, k.alpha, k.status, k.utc FROM cases k JOIN shapes s ON s.sha=k.sha"
                          " WHERE s.parent IS NULL OR s.parent='' OR s.name NOT LIKE '%--%' ORDER BY k.condition, k.cd"):
                table.writerow(r)
                if r[8] is None and (r[12] or "") > previous:
                    failures.append(f"{folder}: {r[0]} at {r[2]}, mesh scale {r[6]}: {r[11]} ({r[12]})")

    # 6. log tails and failures
    logs = out / "logs"
    logs.mkdir(exist_ok=True)
    for name, path, lines in (("watchdog.log", work / "watchdog.log", 200), ("optimizer.log", opt / "opt.log", 200),
                              ("benchmark.log", work / "lab" / "bench.log", 50), ("dataset-sampling.log", work / "lab" / "sample.log", 50),
                              ("mesh05.log", work / "lab-mesh05" / "bench.log", 50), ("mesh03.log", work / "lab-mesh03" / "bench.log", 50),
                              ("meshcoarse.log", work / "lab-meshcoarse" / "bench.log", 50), ("sync.log", work / "lab" / "sync.log", 50)):
        (logs / name).write_text(tail(path, lines) or "(no log yet)\n")
    bad = [t for t in trials if t.get("cd") is None and t.get("utc", "") > previous]
    (logs / "failures.md").write_text(
        f"# Failures since {previous or 'the start'}\n\n- benchmark and mesh-study cases without a result: {len(failures)}\n"
        f"- optimizer trials without a converged result: {len(bad)}\n\n" + "\n".join(f"- {line}" for line in failures[-200:])
        + "\n" + "\n".join(f"- optimizer {t['name']}: {t['status']} ({t['utc']})" for t in bad[-100:]) + "\n", encoding="utf-8")

    (logs / "failed-runs.md").write_text(failed_runs(work, previous), encoding="utf-8", errors="replace")

    # adjoint optimization results from WSL
    def wsl(path):
        path = Path(path).resolve()
        return "/mnt/" + path.drive[0].lower() + path.as_posix()[2:]
    try:
        subprocess.run(["wsl", "-d", "Ubuntu-24.04", "--", "bash", wsl(args.repo / "tools" / "adflow-xcheck" / "export_adjoint.sh"),
                        wsl(out / "adjoint")], timeout=300, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass
    adjoint = []
    for file in sorted((out / "adjoint").glob("*.json")) if (out / "adjoint").is_dir() else []:
        try:
            d = json.loads(file.read_text())
            adjoint.append(f"  - {file.stem}: CD {d.get('cd', 0) * 1e4:.1f} counts, Cm {d.get('cm')}, cells {d.get('cells')}, converged {d.get('converged')}")
        except (ValueError, TypeError):
            pass
    progress = (out / "adjoint" / "progress.txt").read_text(errors="replace") if (out / "adjoint" / "progress.txt").is_file() else "no adjoint folder found"
    adjoint_note = (f"\n## Adjoint (gradient-based) optimizer, automatic line written {utc()}\n\n- install: pyGeo, IDWarp, pyOptSparse "
                    "present in WSL env (see adjoint/README.md)\n- results so far:\n" + "\n".join(adjoint) + "\n- processes:\n```\n" + progress + "```\n")

    # 7. notes: hand-written file kept beside the runs
    notes = work / "review-notes.md"
    (out / "notes.md").write_text((notes.read_text(encoding="utf-8") if notes.is_file() else "# Changes\n\n(none recorded)\n") + adjoint_note, encoding="utf-8")
    (out / "last-sync-utc.txt").write_text(utc() + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
