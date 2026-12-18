#!/usr/bin/env python3
"""Backfill spin-up time and initial coverage for result CSVs written before they were logged.

Older ``training_runner.py`` CSVs count the bring-up (Gazebo, SLAM, Nav2, startup
spin) inside ``elapsed_s``. ``measure`` replays every row's world with the same
method/sim speed only until the explorer dispatches its first goal, records the
sim-time spin-up and the merged-map coverage at that moment, then tears the sim
down and moves on. ``merge`` appends those numbers as new columns
(``training_runner.SPINUP_COLUMNS``) to the original CSVs; existing cells are
left byte-identical. Run from the repo root in a sourced workspace::

    python3 tools/measure_spinup.py measure results/17-12-2026-*.csv
    python3 tools/measure_spinup.py merge results/17-12-2026-*.csv

``measure`` is resumable: raw measurements go to ``results/spinup/<csv>.spinup.csv``
and rows already measured there are skipped. ``--eval`` runs never saved their
worlds; pass the seed-paired classic CSV too and its saved worlds are used.
"""
import argparse
import contextlib
import csv
from datetime import datetime
import os
from pathlib import Path
import signal
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import training_runner as tr  # noqa: E402  (needs the project root on sys.path)

RAW_DIR = tr.RESULTS_DIR / 'spinup'
RAW_COLUMNS = ['episode', 'world', 'world_file', 'mode', 'rl_eval', 'sim_speed',
               'spinup_s', 'initial_coverage', 'wall_s', 'status', 'timestamp']


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def read_rows(result_csv: Path) -> list[dict]:
    """Rows of a training_runner result CSV."""
    with result_csv.open(newline='') as f:
        return list(csv.DictReader(f, delimiter=';'))


def is_rl_eval(result_csv: Path) -> bool:
    """``--eval`` runs are named ``<date>-rl-eval-<id>.csv`` (rows only say ``rl``)."""
    return '-rl-eval-' in result_csv.name


def _usable(path: Path, world_size: str) -> bool:
    """SDF exists with its ``.meta.json`` and, if the row says, the right size."""
    if not path.is_file() or not path.with_suffix('.meta.json').exists():
        return False
    size = tr.read_world_size(path)
    return not (world_size and size is not None and abs(size - float(world_size)) > 1e-6)


def saved_world(name: str, world_size: str) -> Path | None:
    """Find a row's SDF (with its ``.meta.json``) by name under ``worlds/`` (recursively)."""
    for path in sorted(tr.WORLDS_DIR.rglob(name)):
        if _usable(path, world_size):
            return path
    return None


def paired_worlds(result_csvs: list[Path]) -> dict[Path, list[Path]]:
    """Per-episode saved worlds of the CSVs whose worlds are all under ``worlds/``.

    Runs whose worlds were never saved (``--eval`` generated them in ``/tmp``)
    borrow these: a run with the same ``--seed`` and size had the identical
    world sequence, so episode *i* of a saved run of the same size and length
    is the same world. Keyed by CSV; only complete CSVs are offered.
    """
    out: dict[Path, list[Path]] = {}
    for result_csv in result_csvs:
        rows = read_rows(result_csv)
        worlds = [saved_world(r['world'], r.get('world_size', '')) for r in rows]
        if rows and all(worlds):
            out[result_csv] = worlds
    return out


def pair_for(result_csv: Path, rows: list[dict],
             donors: dict[Path, list[Path]]) -> Path | None:
    """Pick a donor CSV (same world size and episode count) from :func:`paired_worlds`."""
    sizes = {r.get('world_size') for r in rows}
    for donor, worlds in donors.items():
        if donor == result_csv or len(worlds) != len(rows):
            continue
        if {r.get('world_size') for r in read_rows(donor)} == sizes:
            return donor
    return None


def resolve_world(row: dict, index: int, donor: Path | None,
                  donors: dict[Path, list[Path]]) -> tuple[Path | None, str]:
    """World to replay for a row, and how it was found.

    Order: saved under its own name; episode *index* of the seed-paired *donor*
    (cross-checked byte-for-byte against the row's ``/tmp`` original if that
    still exists); the ``/tmp`` original itself.
    """
    name, size = row['world'], row.get('world_size', '')
    own = saved_world(name, size)
    if own is not None:
        return own, 'saved'
    tmp = Path('/tmp') / name
    if donor is not None:
        world = donors[donor][index]
        if tmp.is_file() and tmp.read_bytes() != world.read_bytes():
            return None, f'{world} differs from {tmp} – runs were not seed-paired'
        return world, f'paired with episode {row["episode"]} of {donor.name}'
    if _usable(tmp, size):
        return tmp, 'tmp'
    return None, 'not found'


def raw_path(result_csv: Path) -> Path:
    return RAW_DIR / f'{result_csv.stem}.spinup.csv'


def read_raw(path: Path) -> dict[str, dict]:
    """Successful raw measurements keyed by episode number."""
    if not path.exists():
        return {}
    with path.open(newline='') as f:
        return {r['episode']: r for r in csv.DictReader(f, delimiter=';')
                if r['status'] == 'ok'}


def append_raw(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open('a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=RAW_COLUMNS, delimiter=';')
        if write_header:
            writer.writeheader()
        writer.writerow(row)


# ---------------------------------------------------------------------------
# Measuring
# ---------------------------------------------------------------------------

def wait_for_start(proc, timeout_s: float, poll: float = 0.5) -> str:
    """Block until the first goal (``ok``), episode end, launch exit or timeout."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if tr.EXPLORE_START_FILE.exists():
            return 'ok'
        if tr.EPISODE_FILE.exists():
            return 'episode_ended_before_first_goal'
        if proc.poll() is not None:
            return 'ok' if tr.EXPLORE_START_FILE.exists() else 'process_exited'
        time.sleep(poll)
    return 'wall_timeout'


def measure_once(world: Path, mode: str, rl_eval: bool, sim_speed: float,
                 headless: bool, timeout_s: float) -> tuple[str, float | None,
                                                            float | None, float]:
    """Launch *world* and stop at the first dispatched goal.

    Returns ``(status, spinup_s, initial_coverage, wall_s)``.
    """
    for f in (tr.EPISODE_FILE, tr.SIM_ELAPSED_FILE, tr.EXPLORE_START_FILE):
        f.unlink(missing_ok=True)
    cmd = tr.build_launch_cmd(mode, tr.EPISODE_FILE, 0.97, headless, rviz=False,
                              rl_eval=rl_eval)
    print(f'[spinup] Launching: {" ".join(cmd)}  (world {world})')
    start = time.time()
    proc = tr.start_launch(cmd, world, sim_speed)
    try:
        status = wait_for_start(proc, timeout_s)
        # The JSON is written atomically; read it before tearing down.
        spinup, coverage = tr.read_explore_start()
    except KeyboardInterrupt:
        print('\n[spinup] Interrupted – stopping simulation …')
        try:
            tr.kill_launch(proc)
        except KeyboardInterrupt:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            tr._kill_stale_ros_processes()
        raise
    wall_s = time.time() - start
    tr.kill_launch(proc)
    if status == 'ok' and spinup is None:
        status = 'unreadable_start_file'
    return status, spinup, coverage, wall_s


def rl_preflight() -> str | None:
    """Why the frozen RL explorer would fail to start here, or ``None`` if it should not.

    Without torch the explorer dies at start-up and every replay just runs into
    the stuck timeout; without a model ``--eval`` would replay an untrained net.
    """
    # The launch runs on ROS's interpreter, not necessarily the one running this
    # script (e.g. a pyenv shim), so accept the venv's torch for any version.
    sites = sorted((PROJECT_ROOT / '.venv' / 'lib').glob('python3.*/site-packages'))
    if not any((site / 'torch').is_dir() for site in sites):
        return f'no torch in {PROJECT_ROOT / ".venv" / "lib"}/python3.*/site-packages'
    data_dir = Path(os.environ.get('SLAM_RL_DATA_DIR') or PROJECT_ROOT / 'rl_data')
    if not (data_dir / 'agent.pt').is_file():
        return f'no trained model {data_dir / "agent.pt"}'
    return None


def cmd_measure(args: argparse.Namespace) -> int:
    failures = 0
    if any(is_rl_eval(f) for f in args.csv):
        problem = rl_preflight()
        if problem:
            print(f'[spinup] ERROR: RL explorer cannot run: {problem}', file=sys.stderr)
            return 2
    donors = paired_worlds(args.csv)
    for result_csv in args.csv:
        rows = read_rows(result_csv)
        out = raw_path(result_csv)
        done = read_raw(out)
        rl_eval = is_rl_eval(result_csv)
        donor = (pair_for(result_csv, rows, donors)
                 if result_csv not in donors else None)
        print(f'\n[spinup] ═══ {result_csv.name}: {len(rows)} rows, '
              f'{len(done)} already measured → {out}'
              + (f'\n[spinup] worlds not saved – using the seed-paired worlds of {donor.name}'
                 if donor is not None else ''))
        for index, row in enumerate(rows):
            episode = row['episode']
            if episode in done:
                continue
            world, how = resolve_world(row, index, donor, donors)
            if world is None:
                print(f'[spinup] ERROR: world {row["world"]} (episode {episode}): {how}. '
                      'Pass the CSV of the run that saved these worlds as well.',
                      file=sys.stderr)
                failures += 1
                continue
            print(f'[spinup] ep {episode}: {row["world"]} → {world} ({how})')
            sim_speed = float(row.get('sim_speed') or 1.0)
            for attempt in range(1, args.retries + 2):
                status, spinup, coverage, wall_s = measure_once(
                    world, row['mode'], rl_eval, sim_speed, not args.gui, args.timeout)
                print(f'[spinup] {result_csv.name} ep {episode} attempt {attempt}: '
                      f'{status}'
                      + (f', spin-up {spinup:.1f}s sim' if spinup is not None else '')
                      + (f', initial coverage {coverage:.1%}' if coverage is not None else '')
                      + f', {wall_s:.0f}s wall')
                append_raw(out, {
                    'episode': episode,
                    'world': row['world'],
                    'world_file': str(world),
                    'mode': row['mode'],
                    'rl_eval': rl_eval,
                    'sim_speed': f'{sim_speed:g}',
                    'spinup_s': f'{spinup:.3f}' if spinup is not None else '',
                    'initial_coverage': f'{coverage:.4f}' if coverage is not None else '',
                    'wall_s': f'{wall_s:.1f}',
                    'status': status,
                    'timestamp': datetime.now().isoformat(timespec='seconds'),
                })
                time.sleep(tr.INTER_EPISODE_PAUSE)
                if status == 'ok':
                    break
            else:
                failures += 1
    print(f'\n[spinup] Done, {failures} row(s) without a measurement.')
    return 1 if failures else 0


# ---------------------------------------------------------------------------
# Merging
# ---------------------------------------------------------------------------

def merge_lines(lines: list[str], raw: dict[str, dict]) -> tuple[list[str], int]:
    """Append :data:`training_runner.SPINUP_COLUMNS` cells to every line of a CSV.

    Works on raw text so the original cells (and line endings) stay untouched.
    Rows without a measurement get empty cells. Returns the new lines and the
    number of rows filled.
    """
    header = lines[0].rstrip('\r\n')
    columns = header.split(';')
    if any(c in columns for c in tr.SPINUP_COLUMNS):
        raise ValueError('already has spin-up columns')
    i_episode = columns.index('episode')
    i_elapsed = columns.index('elapsed_s')
    out = [header + ';' + ';'.join(tr.SPINUP_COLUMNS) + lines[0][len(header):]]
    filled = 0
    for line in lines[1:]:
        body = line.rstrip('\r\n')
        ending = line[len(body):]
        if not body:
            out.append(line)
            continue
        cells = next(csv.reader([body], delimiter=';'))
        m = raw.get(cells[i_episode])
        spinup = float(m['spinup_s']) if m and m['spinup_s'] else None
        coverage = float(m['initial_coverage']) if m and m['initial_coverage'] else None
        extra = tr.spinup_fields(float(cells[i_elapsed]), spinup, coverage, 'replay')
        filled += spinup is not None
        out.append(body + ';' + ';'.join(extra) + ending)
    return out, filled


def cmd_merge(args: argparse.Namespace) -> int:
    status = 0
    for result_csv in args.csv:
        raw = read_raw(raw_path(result_csv))
        with result_csv.open(newline='') as f:   # keep the original \r\n endings
            lines = f.readlines()
        try:
            merged, filled = merge_lines(lines, raw)
        except ValueError as exc:
            print(f'[spinup] skip {result_csv.name}: {exc}')
            continue
        missing = len(lines) - 1 - filled
        if missing and not args.allow_missing:
            print(f'[spinup] skip {result_csv.name}: {missing} row(s) not measured '
                  '(run `measure` again or pass --allow-missing)', file=sys.stderr)
            status = 1
            continue
        tmp = result_csv.with_suffix('.csv.tmp')
        with tmp.open('w', newline='') as f:
            f.write(''.join(merged))
        os.replace(tmp, result_csv)
        print(f'[spinup] {result_csv.name}: added {len(tr.SPINUP_COLUMNS)} columns, '
              f'{filled} row(s) filled')
    return status


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest='command', required=True)
    p_measure = sub.add_parser('measure', help='replay each row up to the first goal')
    p_measure.add_argument('csv', nargs='+', type=Path, help='result CSVs to backfill')
    p_measure.add_argument('--timeout', type=float, default=300.0,
                           help='wall seconds to wait for the first goal (default 300)')
    p_measure.add_argument('--retries', type=int, default=1,
                           help='extra attempts per row after a failure (default 1)')
    p_measure.add_argument('--gui', action='store_true',
                           help='show the Gazebo GUI (default headless)')
    p_merge = sub.add_parser('merge', help='append the measured columns to the CSVs')
    p_merge.add_argument('csv', nargs='+', type=Path, help='result CSVs to extend')
    p_merge.add_argument('--allow-missing', action='store_true',
                         help='merge even if some rows have no measurement (cells left empty)')
    args = parser.parse_args()
    try:
        return cmd_measure(args) if args.command == 'measure' else cmd_merge(args)
    except KeyboardInterrupt:
        print('\n[spinup] Interrupted by user.')
        return 130


if __name__ == '__main__':
    sys.exit(main())
