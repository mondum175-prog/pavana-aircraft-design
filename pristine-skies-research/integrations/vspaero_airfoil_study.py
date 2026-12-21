"""Acquire isolated A-71 wing data for a VSPAERO-only airfoil benchmark."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import time
import xml.etree.ElementTree as ET

import numpy as np

from ps.core import FOOTER, ROOT, VSP, digest, identity, legacy


WORK = ROOT.parents[1] / 'work'
OUTPUT = WORK / 'airfoil_tandem/vspaero_native'
ARCHIVE = WORK / 'fine_load_resolution/A71'
MODEL = ARCHIVE / 't1794538877514004900/tc1160000000/cad/model.vsp3'
REFERENCE = (ARCHIVE / 'r1/evaluation/verification/refinement/point-9001'
             / 'Pristine_Skies_Mk_II_A_MC_Operating_P0.vspaero')
WING = 'Pristine_Skies_Mk_II_A_FuelVolume_v07_MainWing'
STATION = 1
ANGLES = (0., 1., 2., 3.)
X = (1 - np.cos(np.linspace(0, np.pi, 201))) / 2
GRID = (7, 17)
WAKE_ITERATIONS = 48
WAKE_NODES = 8
OUTPUT_KEYS = ('CLtot', 'CDiw', 'CMytot')
CONDITIONS = ('mach', 'alpha_deg', 'reynolds')
OUTPUT_NAMES = ('cl', 'cdiw', 'cmy')
PLANFORM_PARAMETERS = {'TotalArea', 'TotalSpan', 'TotalChord', 'TotalProjSpan', 'Taper', 'Aspect',
                       'Root_Chord', 'Tip_Chord', 'Twist', 'Span', 'Sweep', 'Dihedral',
                       'X_Rel_Location', 'Y_Rel_Location', 'Z_Rel_Location', 'Sym_Planar_Flag'}
DESIGNS = [(0., 0.), (.003, .005)] + sorted(
    {(round(float(c), 5), round(float(t), 5))
     for c in np.linspace(-.0045, .0045, 7) for t in np.linspace(-.0075, .0075, 7)}
    - {(0., 0.), (.003, .005)}, key=lambda pair: (abs(pair[0]) + abs(pair[1]), pair))


@dataclass(frozen=True)
class Cohort:
    directory: Path
    geom_set: int
    thin_set: int
    wake_iterations: int
    wake_relaxation: float
    offsets: tuple


THICK = Cohort(OUTPUT, 0, -1, WAKE_ITERATIONS, .25, ('camber', 'thickness'))
THIN = Cohort(OUTPUT / 'thin_camber', -1, 9, 64, .5, ('fore_camber', 'aft_camber'))


@contextmanager
def lock(cohort):
    import msvcrt

    cohort.directory.mkdir(parents=True, exist_ok=True)
    with (cohort.directory / 'acquisition.lock').open('a+b') as handle:
        handle.seek(0, os.SEEK_END)
        if not handle.tell():
            handle.write(b'0')
            handle.flush()
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def wing_node(path):
    root = ET.parse(path).getroot()
    geoms = root.findall('./Vehicle/Geom')
    wing, = [geom for geom in geoms if geom.findtext('ParmContainer/Name') == WING]
    return wing, len(geoms)


def curves(wing):
    return [curve for curve in wing.findall('.//XSecCurve') if curve.find('FileAirfoil') is not None]


def section(curve, x):
    parameters = curve.find('ParmContainer/XSecCurve')
    scale = float(parameters.find('ThickChord').attrib['Value']) / float(
        parameters.find('BaseThickChord').attrib['Value'])
    surfaces = []
    for name in ('UpperPnts', 'LowerPnts'):
        encoded = curve.findtext(f'FileAirfoil/{name}').strip().rstrip(',')
        points = np.fromstring(encoded, sep=',').reshape(-1, 3)
        if np.any(np.diff(points[:, 0]) <= 0):
            raise ValueError('Unexpected native section point ordering')
        surfaces.append(np.interp(x, points[:, 0], points[:, 1]) * scale)
    return np.array(surfaces)


def perturb(base, first, second, cohort=THICK):
    class_shape = np.sqrt(X) * (1 - X)
    camber_basis = class_shape * (1 - X) ** 2
    mid = base.mean(axis=0) + first * camber_basis / camber_basis.max()
    gap = base[0] - base[1]
    if cohort.thin_set == -1:
        thickness_basis = class_shape * X * (1 - X)
        gap += second * thickness_basis / thickness_basis.max()
    else:
        aft_camber = class_shape * X ** 2
        mid += second * aft_camber / aft_camber.max()
    if gap[0] != 0 or np.any(gap[1:] <= 0):
        raise ValueError('Perturbation has a crossed or open leading edge')
    return np.stack((mid + gap / 2, mid - gap / 2))


def references():
    values = {key.strip(): value.strip() for key, value in
              (line.split('=', 1) for line in REFERENCE.read_text().splitlines() if '=' in line)}
    field_names = {'Sref': 'Sref', 'cref': 'Cref', 'bref': 'Bref', 'Xcg': 'X_cg', 'Ycg': 'Y_cg', 'Zcg': 'Z_cg',
                   'MachStart': 'Mach', 'ReCref': 'ReCref', 'Vinf': 'Vinf', 'Rho': 'Rho'}
    return {key: float(values[field]) for key, field in field_names.items()}


def script(ref, cohort=THICK, *, angles=ANGLES, solver_threads=2, mesh=GRID, wake_nodes=WAKE_NODES):
    if solver_threads not in (1, 2):
        raise ValueError('VSPAERO must use one or two threads per solver')
    lines = [
        f'void main(){{ReadVSPFile("{MODEL.as_posix()}");Print("VERSION "+GetVSPVersion());',
        'array<string>@ gs=FindGeoms();string wing="";int count=0;',
        f'for(uint i=0;i<gs.length();i++){{if(GetGeomName(gs[i])=="{WING}"){{wing=gs[i];count++;}}}}',
        'if(count!=1){Print("ERR: archived main wing not unique");return;}',
        'for(uint i=0;i<gs.length();i++){if(gs[i]!=wing)DeleteGeom(gs[i]);}Update();',
        'array<string>@ remaining=FindGeoms();if(remaining.length()!=1){Print("ERR: extra geometry");return;}',
        'string surf=GetXSecSurf(wing,0);',
        'if(GetNumXSec(surf)!=3){Print("ERR: archived wing section count changed");return;}',
        f'ReadFileAirfoil(GetXSec(surf,{STATION}),"section.dat");Update();',
        f'double tc=GetParmVal(wing,"BaseThickChord","XSecCurve_{STATION}");',
        f'SetParmVal(wing,"ThickChord","XSecCurve_{STATION}",tc);',
        'array<string>@ ids=GetGeomParmIDs(wing);',
        f'for(uint i=0;i<ids.length();i++){{if(GetParmName(ids[i])=="SectTess_U")SetParmVal(ids[i],{mesh[0]});',
        f'if(GetParmName(ids[i])=="Tess_W")SetParmVal(ids[i],{mesh[1]});}}',
        'SetSetFlag(wing,9,true);Update();WriteVSPFile("wing.vsp3",SET_ALL);SetVSP3FileName("point.vsp3");',
    ]
    for analysis in ('VSPAEROComputeGeometry', 'VSPAEROSweep'):
        lines.append(f'SetAnalysisInputDefaults("{analysis}");')
        integers = {'GeomSet': cohort.geom_set, 'ThinGeomSet': cohort.thin_set, 'Symmetry': 0}
        if analysis == 'VSPAEROSweep':
            integers.update(RefFlag='MANUAL_REF', NCPU=solver_threads, WakeNumIter=cohort.wake_iterations,
                            NumWakeNodes=wake_nodes, FixedWakeFlag=0, AlphaNpts=len(angles),
                            BetaNpts=1, MachNpts=1, ReCrefNpts=1)
        lines.extend(f'SetIntAnalysisInput("{analysis}","{key}",array<int>={{{value}}});'
                     for key, value in integers.items())
        if analysis == 'VSPAEROSweep':
            values = {**ref, 'MachEnd': ref['MachStart'], 'ReCrefEnd': ref['ReCref'],
                      'AlphaStart': angles[0], 'AlphaEnd': angles[-1], 'BetaStart': 0.,
                      'BetaEnd': 0., 'WakeRelax': cohort.wake_relaxation}
            lines.extend(f'SetDoubleAnalysisInput("{analysis}","{key}",array<double>={{{value:.16g}}});'
                         for key, value in values.items())
        lines.append(f'ExecAnalysis("{analysis}");')
    lines.append(FOOTER)
    return '\n'.join(lines)


def polar_rows(path):
    lines = path.read_text(errors='replace').splitlines()
    index, = [i for i, line in enumerate(lines) if line.split()[:3] == ['Beta', 'Mach', 'AoA']]
    header = lines[index].split()
    return [dict(zip(header, map(float, line.split()), strict=True)) for line in lines[index + 1:] if line.strip()]


def labels(folder, ref, *, angles=ANGLES):
    from runner import history, screen

    angle_error = f'Expected {len(angles)} fixed-angle cases in polar and history'
    by_angle = {angle: [] for angle in angles}
    # Use the native angle readback tolerance across decimal rounding boundaries.
    for row in history(folder / 'point.history'):
        matches = [angle for angle in by_angle if abs(row['AoA'] - angle) <= 1e-9]
        if len(matches) != 1:
            raise ValueError(angle_error)
        by_angle[matches[0]].append(row)
    rows = polar_rows(folder / 'point.polar')
    if len(rows) != len(angles) or len(by_angle) != len(angles) or not all(by_angle.values()):
        raise ValueError(angle_error)
    result = []
    for angle, row in zip(angles, rows, strict=True):
        history_rows = by_angle[angle]
        check = screen(history_rows)
        applicable_checks = {key: value for key, value in check.get('checks', {}).items()
                             if key not in {'lift_residual', 'moment_residual'}}
        stability = bool(applicable_checks) and all(applicable_checks.values())
        conditions = np.array([row['Mach'], row['AoA'], row['Re/1e6']])
        expected = np.array([ref['MachStart'], angle, ref['ReCref'] / 1e6])
        if not np.allclose(conditions, expected, rtol=0, atol=1e-5):
            raise ValueError(f'Polar conditions differ from the declared sweep at {angle} degrees')
        output = [row[key] for key in OUTPUT_KEYS]
        if not np.isfinite(output).all():
            raise ValueError(f'Polar has nonfinite outputs at {angle} degrees')
        matches = np.allclose(output, [history_rows[-1][key] for key in OUTPUT_KEYS], rtol=1e-6, atol=2e-8)
        result.append({'conditions': [float(x) for x in (expected * [1, 1, 1e6])],
                       'outputs': output, 'history_polar_agree': bool(matches),
                       'numerical_screen': check, 'applied_fixed_alpha_checks': applicable_checks,
                       'accepted': bool(stability and matches)})
    return result


def planform(wing):
    return [(element.tag, float(element.attrib['Value'])) for element in wing.iter()
            if element.tag in PLANFORM_PARAMETERS and 'Value' in element.attrib]


def geometry_readback(folder, proposal, cohort=THICK, *, allow_section_thickness_change=False):
    native, count = wing_node(folder / 'wing.vsp3')
    original, _ = wing_node(MODEL)
    actual_planform, source_planform = planform(native), planform(original)
    if (count != 1 or [key for key, _ in actual_planform] != [key for key, _ in source_planform]
            or not np.allclose([value for _, value in actual_planform], [value for _, value in source_planform],
                               rtol=0, atol=1e-9)):
        raise ValueError('Native readback has unexpected components or planform changes')
    installed = curves(native)
    source = curves(original)
    if len(installed) != len(source) or any(
            not np.allclose(section(installed[i], X), section(source[i], X), rtol=0, atol=2e-7)
            for i in range(len(source)) if i != STATION):
        raise ValueError('Native readback has unexpected root or tip section drift')
    actual = section(installed[STATION], X)
    delta = np.max(np.abs(actual - proposal))
    if delta > 2e-6:
        raise ValueError(f'Installed interior section differs by {delta:.8g} chords')
    key_lines = (folder / 'point.vkey').read_text(encoding='utf-8').splitlines()
    start, = [i for i, line in enumerate(key_lines) if line.startswith('# part#,geom#,surf#,gname,gid,thick,plate,')]
    halves = [line.split(',') for line in key_lines[start + 1:start + 3] if line]
    # OpenVSP 3.51.1 exports thick surfaces as _S/1/0 and wing camber surfaces as _C/0/3.
    mode, suffix = (['1', '0'], '_S') if cohort.thin_set == -1 else (['0', '3'], '_C')
    if (len(halves) != 2 or key_lines[start + 3].strip() or {part[2] for part in halves} != {'0', '1'}
            or len({part[4] for part in halves}) != 1
            or any(part[3] != WING + suffix or part[5:7] != mode for part in halves)):
        raise ValueError('Solver geometry keys do not confirm the requested representation of the two wing halves')
    base = section(source[STATION], X)
    change = actual - base
    gap_error = float(np.max(np.abs(change[0] - change[1])))
    if cohort.thin_set != -1 and not allow_section_thickness_change and gap_error > 4e-7:
        raise ValueError('The camber-only cohort changed interior section thickness')
    return actual, {'component_count': count, 'unchanged_planform_fields': len(actual_planform),
                    'thick_surface_count': 2 if cohort.thin_set == -1 else 0,
                    'thin_surface_count': 0 if cohort.thin_set == -1 else 2,
                    'interior_station': STATION, 'max_camber_change_over_chord': float(np.max(np.abs(change.mean(axis=0)))),
                    'max_thickness_change_over_chord': gap_error, 'max_abs_error_over_chord': float(delta),
                    'max_thickness_ratio': float(np.max(actual[0] - actual[1]))}


def inspect_outputs(folder, result, proposal, ref, cohort):
    console = (folder / 'console.log').read_text(errors='replace')
    if result['exit_code'] or 'ERR:' in console or 'API_ERROR:' in console or 'OpenVSP 3.51.1' not in console:
        raise ValueError('OpenVSP script did not complete cleanly on the expected revision')
    actual, validation = geometry_readback(folder, proposal, cohort)
    result['shape'] = actual.tolist()
    result['geometry_readback'] = validation
    result['rows'] = labels(folder, ref)
    if all(row['accepted'] for row in result['rows']):
        result['status'] = 'accepted'


def acquire(job, base, ref, code, timeout, cohort):
    from runner import save, stop_tree

    index, (first, second) = job
    folder = cohort.directory / f's{index + 1:02d}'
    key = identity({'baseline_sha256': digest(MODEL), 'script_sha256': identity(code),
                    **dict(zip(cohort.offsets, (first, second), strict=True))})
    receipt = folder / 'result.json'
    if receipt.is_file():
        existing = json.loads(receipt.read_text(encoding='utf-8'))
        if existing['id'] != key:
            raise ValueError(f'Identity mismatch for {folder}')
        return existing
    folder.mkdir(exist_ok=False)
    proposal = perturb(base, first, second, cohort)
    coordinates = np.column_stack((np.r_[X[::-1], X[1:]], np.r_[proposal[0, ::-1], proposal[1, 1:]]))
    np.savetxt(folder / 'section.dat', coordinates, fmt='%.10f', header=f'A71 research section {index + 1}', comments='')
    driver = folder / 'acquire.vspscript'
    driver.write_text(code, encoding='utf-8')
    result = {'id': key, 'ordinal': index + 1, 'status': 'failed', 'rows': [],
              **{f'{name}_offset_over_chord': value for name, value in zip(cohort.offsets, (first, second), strict=True)}}
    start = time.monotonic()
    try:
        with (folder / 'console.log').open('wb') as log:
            process = subprocess.Popen([str(VSP / 'vspscript.exe'), '-script', driver.name], cwd=folder,
                                       stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW,
                                       env={**os.environ, 'OMP_NUM_THREADS': '2'})
            try:
                result['exit_code'] = process.wait(timeout=timeout)
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                stop_tree(process)
                raise
        inspect_outputs(folder, result, proposal, ref, cohort)
    except (OSError, ValueError, KeyError, StopIteration, subprocess.TimeoutExpired) as error:
        result['error'] = str(error)
    result['runtime_s'] = time.monotonic() - start
    save(receipt, result)
    return result


def package(results, ref, base, cohort):
    from runner import atomic_replace, save

    checked = []
    for raw in results:
        result = dict(raw)
        folder = cohort.directory / f"s{result['ordinal']:02d}"
        if result.get('exit_code') is not None:
            first, second = [result[f'{name}_offset_over_chord'] for name in cohort.offsets]
            proposal = perturb(base, first, second, cohort)
            result.update(status='failed', rows=[])
            result.pop('error', None)
            try:
                inspect_outputs(folder, result, proposal, ref, cohort)
            except (OSError, ValueError, KeyError, StopIteration) as error:
                result['error'] = str(error)
        if result != raw:
            initial = folder / 'result.initial.json'
            if not initial.exists():
                save(initial, raw)
            save(folder / 'result.json', result)
        result['files'] = {name: digest(folder / name) for name in (
            'acquire.vspscript', 'section.dat', 'console.log', 'wing.vsp3', 'point.vspaero', 'point.vkey',
            'point.polar', 'point.history', 'point.vspgeom', 'result.json', 'result.initial.json')
                           if (folder / name).is_file()}
        checked.append(result)
    clean = [result for result in checked if result['status'] == 'accepted']
    report = {'scope': 'A-71 isolated wing, local VSPAERO potential-flow research labels',
              'openvsp_version': '3.51.1', 'model': str(MODEL), 'model_sha256': digest(MODEL),
              'reference_file': str(REFERENCE), 'reference': ref, 'wing': WING, 'station_index': STATION,
              'mesh': list(GRID), 'wake_iterations': cohort.wake_iterations, 'wake_nodes': WAKE_NODES,
              'wake_relaxation': cohort.wake_relaxation, 'alpha_deg': list(ANGLES),
              'geometry_set': cohort.geom_set, 'thin_geometry_set': cohort.thin_set, 'offsets': list(cohort.offsets),
              'case_screen': 'Fixed-angle history stability, symmetry residual and polar agreement. Lift and pitching-moment trim residuals are inapplicable to this isolated wing sweep.',
              'attempts': [{key: value for key, value in row.items() if key != 'shape'} for row in checked],
              'accepted_shapes': len(clean), 'accepted_rows': sum(len(row['rows']) for row in clean),
              'vspscript_sha256': digest(VSP / 'vspscript.exe'), 'vspaero_sha256': digest(VSP / 'vspaero.exe')}
    if clean:
        rows = [(result, row) for result in clean for row in result['rows']]
        archive = cohort.directory / 'dataset.npz'
        staging = cohort.directory / 'dataset.pending.npz'
        np.savez_compressed(staging, x=X, shapes=np.array([result['shape'] for result, _ in rows]),
                            group_ids=np.array([result['id'] for result, _ in rows]),
                            conditions=np.array([row['conditions'] for _, row in rows]),
                            outputs=np.array([row['outputs'] for _, row in rows]),
                            condition_names=np.array(CONDITIONS), output_names=np.array(OUTPUT_NAMES))
        atomic_replace(staging, archive)
        report['dataset'] = str(archive)
        report['dataset_sha256'] = digest(archive)
    save(cohort.directory / 'manifest.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, default=2)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--timeout', type=int, default=300)
    parser.add_argument('--cohort', choices=('thick', 'thin-camber'), default='thick')
    parser.add_argument('--recheck', action='store_true', help='Read completed artifacts without running VSPAERO')
    args = parser.parse_args()
    if not 1 <= args.limit <= len(DESIGNS) or not 1 <= args.workers <= 4 or args.timeout < 30:
        parser.error('Expected a bounded design count, one to four workers, and a positive timeout of at least 30 seconds')
    legacy()
    cohort = THIN if args.cohort == 'thin-camber' else THICK
    ref = references()
    base = section(curves(wing_node(MODEL)[0])[STATION], X)
    code = script(ref, cohort)
    if args.recheck:
        with lock(cohort):
            receipts = sorted(cohort.directory.glob('s*/result.json'))[:args.limit]
            results = [json.loads(path.read_text(encoding='utf-8')) for path in receipts]
            report = package(results, ref, base, cohort)
        print(f"Accepted {report['accepted_shapes']} of {len(results)} shapes from saved cases")
        return
    with lock(cohort), ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = []
        for result in pool.map(lambda job: acquire(job, base, ref, code, args.timeout, cohort), enumerate(DESIGNS[:args.limit])):
            results.append(result)
            print(f"shape {result['ordinal']}: {result['status']} in {result['runtime_s']:.1f}s", flush=True)
        report = package(results, ref, base, cohort)
    print(f"Accepted {report['accepted_shapes']} of {len(results)} shapes")


if __name__ == '__main__':
    main()
