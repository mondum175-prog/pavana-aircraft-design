"""Evaluate explicit A-71 airfoil candidates by direct matched-lift VSPAERO solves."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
import math
import os
from pathlib import Path
import re
import subprocess
import time

import numpy as np

from ps.core import VSP, digest, finite, identity, legacy, read
from . import vspaero_airfoil_study as study


OUTPUT = study.WORK / 'airfoil_tandem/vspaero_optimum/native'
TARGETS = (.30, .35, .40)
LIFT_TOLERANCE = 2e-5
MAX_POINT_ATTEMPTS = 4
MAX_CANDIDATES = 12
BASELINE = 'wing-baseline'
PARAMETERS = ('fore_camber_offset_over_chord', 'aft_camber_offset_over_chord')
REPLAY_ARTIFACTS = (
    'section.dat', 'acquire.vspscript', 'console.log', 'wing.vsp3',
    'point.vspaero', 'point.vkey', 'point.history', 'point.polar', 'point.vspgeom',
)


def candidates(path):
    items = [] if path is None else read(path)['candidates']
    if not isinstance(items, list) or len(items) > MAX_CANDIDATES:
        raise ValueError(f'Expected a list with at most {MAX_CANDIDATES} candidates')
    result = {BASELINE: (0., 0.)}
    for item in items:
        name = item['id']
        if not isinstance(name, str) or not re.fullmatch(r'[a-z][a-z0-9-]{2,39}', name):
            raise ValueError('Candidate IDs must use 3–40 lowercase letters, digits and hyphens')
        if name in result or re.fullmatch(r'con|prn|aux|nul|com[0-9]|lpt[0-9]', name):
            raise ValueError(f'Reserved or duplicate candidate ID {name}')
        offsets = tuple(finite(item[key], key) for key in PARAMETERS)
        if any(abs(value) > limit + 1e-12 for value, limit in zip(offsets, (.0045, .0075), strict=True)):
            raise ValueError(f'{name} exceeds the camber range used in the native cohort')
        result[name] = offsets
    return result


def verify_inputs(path, ref, angles, cohort, *, wake_nodes=study.WAKE_NODES):
    """Confirm installed solver inputs against the fixed operating conditions."""
    parsed = {key.strip(): value.strip() for key, value in
              (line.split('=', 1) for line in path.read_text().splitlines() if '=' in line)}
    expected = {**ref, 'Symmetry': 0, 'Beta': 0, 'NumWakeNodes': wake_nodes,
                'WakeIters': cohort.wake_iterations, 'WakeRelax': cohort.wake_relaxation}
    aliases = {'cref': 'Cref', 'bref': 'Bref', 'Xcg': 'X_cg', 'Ycg': 'Y_cg', 'Zcg': 'Z_cg',
               'MachStart': 'Mach'}
    for key, desired in expected.items():
        name = aliases.get(key, key)
        if not math.isclose(float(parsed[name]), desired, rel_tol=1e-10, abs_tol=1e-10):
            raise ValueError(f'Native setting {name} differs from the declared value')
    installed = tuple(map(float, parsed['AoA'].split(',')))
    if len(installed) != len(angles) or not np.allclose(installed, angles, rtol=0, atol=1e-9):
        raise ValueError('Installed solver angles differ from the requested cases')
    return installed


def native_case_identity(lineage, proposal, code, *, allow_section_thickness_change=False):
    payload = {**lineage, 'section': proposal.tolist(), 'script': code}
    if allow_section_thickness_change:
        payload['section_installation'] = 'published_profile_v1'
    return identity(payload)


def native_cases(folder, proposal, angles, ref, cohort, lineage, timeout, *, solver_threads=2,
                 allow_section_thickness_change=False):
    from runner import save, stop_tree

    code = study.script(ref, cohort, angles=angles, solver_threads=solver_threads)
    key = native_case_identity(lineage, proposal, code,
                               allow_section_thickness_change=allow_section_thickness_change)
    stage = folder / key[:20]
    stage.mkdir(parents=True, exist_ok=True)
    for prior in sorted(stage.glob('attempt-*/result.json'), reverse=True):
        previous = read(prior)
        if previous['id'] != key:
            raise ValueError(f'Native receipt identity mismatch at {prior}')
        if (previous['status'] == 'accepted' and set(previous['files']) == set(REPLAY_ARTIFACTS)
                and all((prior.parent / name).is_file() and digest(prior.parent / name) == saved_hash
                        for name, saved_hash in previous['files'].items())):
            return previous

    occupied = [int(path.name.split('-')[-1]) for path in stage.glob('attempt-*') if path.is_dir()]
    attempt = stage / f'attempt-{max(occupied, default=0) + 1:03d}'
    attempt.mkdir()
    coordinates = np.column_stack((np.r_[study.X[::-1], study.X[1:]],
                                   np.r_[proposal[0, ::-1], proposal[1, 1:]]))
    np.savetxt(attempt / 'section.dat', coordinates, fmt='%.10f', header='A-71 interior airfoil', comments='')
    driver = attempt / 'acquire.vspscript'
    driver.write_text(code, encoding='utf-8')
    result = {'id': key, 'path': str(attempt), 'status': 'failed', 'rows': [], 'solver_threads': solver_threads,
              'requested_angles_deg': list(angles)}
    start = time.monotonic()
    try:
        with (attempt / 'console.log').open('wb') as log:
            process = subprocess.Popen([str(VSP / 'vspscript.exe'), '-script', driver.name], cwd=attempt,
                                       stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW,
                                       env={**os.environ, 'OMP_NUM_THREADS': str(solver_threads)})
            try:
                result['exit_code'] = process.wait(timeout=timeout)
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                stop_tree(process)
                raise
        console = (attempt / 'console.log').read_text(errors='replace')
        if result['exit_code'] or 'ERR:' in console or 'API_ERROR:' in console or 'OpenVSP 3.51.1' not in console:
            raise ValueError('Native VSPAERO execution did not complete cleanly')
        _, result['geometry_readback'] = study.geometry_readback(
            attempt, proposal, cohort, allow_section_thickness_change=allow_section_thickness_change)
        installed = verify_inputs(attempt / 'point.vspaero', ref, angles, cohort)
        rows = study.labels(attempt, ref, angles=installed)
        polar = study.polar_rows(attempt / 'point.polar')
        for row, actual in zip(rows, polar, strict=True):
            row['actual_alpha_deg'] = actual['AoA']
            if not math.isclose(actual['AoA'], row['conditions'][1], rel_tol=0, abs_tol=1e-9):
                raise ValueError('Polar angle differs from the installed solver input')
        result['rows'] = rows
        if all(row['accepted'] for row in rows):
            result['status'] = 'accepted'
        else:
            result['error'] = 'Native history stability or polar agreement check failed'
    except (OSError, ValueError, KeyError, StopIteration, subprocess.TimeoutExpired) as error:
        result['error'] = str(error)
    result['runtime_s'] = time.monotonic() - start
    result['files'] = {name: digest(attempt / name) for name in REPLAY_ARTIFACTS if (attempt / name).is_file()}
    save(attempt / 'result.json', result)
    return result


def matched_point(target, sweep, solve):
    # Sweep points bracket alpha. The result always comes from an isolated direct case.
    lift = [row['outputs'][0] for row in sweep]
    if min(np.diff(lift), default=0) <= 0 or not lift[0] <= target <= lift[-1]:
        return {'target_cl': target, 'status': 'unsupported',
                'error': 'Lift target is outside a strictly increasing native alpha bracket'}
    upper = min(max(int(np.searchsorted(lift, target)), 1), len(lift) - 1)
    low_cl, high_cl = lift[upper - 1:upper + 1]
    low_alpha, high_alpha = [row['actual_alpha_deg'] for row in sweep[upper - 1:upper + 1]]
    attempts = []
    result = {'target_cl': target, 'status': 'not_matched', 'attempts': attempts}
    for _ in range(MAX_POINT_ATTEMPTS):
        fraction = (target - low_cl) / (high_cl - low_cl)
        alpha = round(low_alpha + fraction * (high_alpha - low_alpha), 10)
        point = solve((alpha,))
        if attempts and point['id'] == attempts[-1]['id']:
            break
        attempts.append(point)
        if point['status'] != 'accepted':
            result['error'] = f'Native target attempt did not pass: {point.get("error", "unknown reason")}'
            break
        row, = point['rows']
        current_cl, drag, moment = row['outputs']
        error = current_cl - target
        result.update(actual_cl=current_cl, cl_error=error, alpha_deg=row['actual_alpha_deg'],
                      cdiw=drag, cmy=moment, receipt_path=point['path'])
        if abs(error) <= LIFT_TOLERANCE:
            result['status'] = 'matched'
            return result
        if error < 0:
            low_cl, low_alpha = current_cl, row['actual_alpha_deg']
        else:
            high_cl, high_alpha = current_cl, row['actual_alpha_deg']
    result.setdefault('error', 'Direct target-lift tolerance was not satisfied')
    return result


def evaluate(name, offsets, base, ref, cohort, targets, lineage, timeout, *, solver_threads=2):
    proposal = study.perturb(base, *offsets, cohort)
    folder = cohort.directory / name
    def solve(angles):
        return native_cases(folder, proposal, angles, ref, cohort, lineage, timeout, solver_threads=solver_threads)

    bracket = solve(study.ANGLES)
    result = {'id': name, 'status': 'native_failed', 'sweep': bracket, 'matched_points': [],
              'solver_threads': solver_threads,
              **dict(zip(PARAMETERS, offsets, strict=True))}
    if bracket['status'] != 'accepted':
        return result
    points = [matched_point(target, bracket['rows'], solve) for target in targets]
    result['matched_points'] = points
    result['status'] = 'matched' if all(point['status'] == 'matched' for point in points) else 'not_matched'
    return result


def rank(results, baseline):
    if baseline['status'] != 'matched':
        return []
    ranking = []
    for result in results:
        if result['status'] != 'matched':
            continue
        ratios = []
        for actual, reference in zip(result['matched_points'], baseline['matched_points'], strict=True):
            if actual['target_cl'] != reference['target_cl']:
                raise ValueError('Cannot score different lift targets')
            ratio = actual['cdiw'] / reference['cdiw']
            ratios.append(ratio)
            actual.update(cdiw_ratio=ratio, cdiw_delta=actual['cdiw'] - reference['cdiw'],
                          cmy_delta=actual['cmy'] - reference['cmy'],
                          alpha_delta_deg=actual['alpha_deg'] - reference['alpha_deg'])
        score = sum(ratios) / len(ratios)
        ranking.append({'id': result['id'], 'mean_cdiw_ratio': score,
                        'mean_induced_drag_reduction_percent': 100 * (1 - score)})
    return sorted(ranking, key=lambda result: (result['mean_cdiw_ratio'], result['id']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidates', type=Path, help='JSON list under the candidates key. Omit for the baseline only.')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--targets', type=float, nargs='+', default=TARGETS)
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=4)
    parser.add_argument('--solver-threads', type=int, choices=(1, 2), default=2)
    parser.add_argument('--timeout', type=int, default=90)
    args = parser.parse_args()
    targets = sorted(set(args.targets))
    if (not args.output.resolve().is_relative_to(OUTPUT.parent.resolve()) or not 1 <= len(targets) <= 3
            or any(not .241254 <= target <= .425329 for target in targets) or args.timeout < 30):
        parser.error('Use an isolated optimization output, 1–3 supported lift targets, and timeout >=30 seconds')
    legacy()
    from runner import save

    jobs = candidates(args.candidates)
    ref = study.references()
    cohort = replace(study.THIN, directory=args.output.resolve())
    base = study.section(study.curves(study.wing_node(study.MODEL)[0])[study.STATION], study.X)
    lineage = {'model_sha256': digest(study.MODEL), 'ref_sha256': digest(study.REFERENCE),
               'vspscript_sha256': digest(VSP / 'vspscript.exe'), 'vspaero_sha256': digest(VSP / 'vspaero.exe')}
    records = {}
    with study.lock(cohort), ThreadPoolExecutor(max_workers=args.workers) as pool:
        tasks = [pool.submit(evaluate, name, offsets, base, ref, cohort, targets, lineage, args.timeout,
                             solver_threads=args.solver_threads)
                 for name, offsets in jobs.items()]
        for task in as_completed(tasks):
            result = task.result()
            records[result['id']] = result
            print(f"{result['id']}: {result['status']}, "
                  f"{sum(point['status'] == 'matched' for point in result['matched_points'])}/{len(targets)} targets",
                  flush=True)
        baseline = records[BASELINE]
        results = [records[name] for name in jobs if name != BASELINE]
        ranking = rank(results, baseline)
        summary = {'scope': 'Isolated A-71 camber wing at common lift, thin-surface potential flow',
                   'reference': ref, 'lineage': lineage, 'targets_cl': targets, 'mesh': list(study.GRID),
                   'wake_max_iterations': cohort.wake_iterations, 'wake_nodes': study.WAKE_NODES,
                   'wake_relaxation': cohort.wake_relaxation, 'lift_tolerance': LIFT_TOLERANCE,
                   'native_runner_sha256': digest(Path(__file__)),
                   'candidate_input_sha256': digest(args.candidates) if args.candidates else None,
                   'metric': 'Mean of direct native CDiw ratios at each lift target relative to the native baseline',
                   'baseline': baseline, 'candidates': results, 'ranked': ranking}
        save(cohort.directory / 'summary.json', summary)
    if baseline['status'] != 'matched':
        raise SystemExit('Baseline had an unresolved matched-lift target. No candidate ranking was issued.')
    if ranking:
        print(f"Top tested candidate: {ranking[0]['id']}, "
              f"{ranking[0]['mean_induced_drag_reduction_percent']:.4f}% mean CDiw improvement", flush=True)
    elif results:
        raise SystemExit('No candidate reached every declared lift target.')


if __name__ == '__main__':
    main()
