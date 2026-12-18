"""CPU contracts for the Main launcher, retained goals and versioned evidence."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from core import grouped_summary, read, write
from evaluate import apply_stage_score
from formal_scoring import LiveScorer, PROTOCOL, compact
from leaderboard import PhaseScorer, bindings, replay, sample_step, verdict


def observation(flags, time=1., terminal=False):
    return dict(sim_time=time, terminal=terminal, constraints_ok=True, terminated=False, valid=True,
                phases={f'H09-0{i}': dict(complete=bool(flag), evidence={})
                        for i, flag in enumerate(flags, 1)})


class LeaderboardTests(unittest.TestCase):
    def test_all_main_phase_budgets(self):
        module, _, _ = bindings()
        tasks = module.load_rubric()['tasks']
        self.assertEqual(len(tasks), 40)
        for task in tasks:
            with self.subTest(task=task['id']):
                sc = PhaseScorer(task['id'], 0., module)
                sc.update(dict(observation([], terminal=True),
                               phases={p['id']: dict(complete=True) for p in task['phases']}))
                snap = sc.finish(True)
                self.assertEqual(verdict(snap), 'SUCCESS')
                self.assertAlmostEqual(snap['official_score'], 100.)
                self.assertFalse(snap['scoring_policy']['quality_affects_score'])

    def test_terminal_constraints_and_unknown_phases(self):
        module, _, _ = bindings()
        for changes in (dict(constraints_ok=False), dict(fatal_events=[dict(code='fall')]), dict(terminal=False)):
            sc = PhaseScorer('H09', 0., module)
            sc.update(dict(observation([1]*4, terminal=True), **changes))
            snap = sc.finish(False)
            self.assertEqual(verdict(snap), 'FAILURE')
            self.assertAlmostEqual(snap['official_score'], 100.)
        sc = PhaseScorer('H09', 0., module)
        sc.update(observation([1, 0]))
        self.assertEqual(verdict(sc.finish(False)), 'REVIEW')

    def test_live_and_cli_recheck_retained_goals(self):
        self.assertEqual([sample_step(i) for i in range(5)], [0, 42, 83, 125, 167])
        self.assertEqual(sample_step(2160), 90000)
        module, _, sources = bindings()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = SimpleNamespace(task=dict(id='H09'), model=SimpleNamespace(opt=SimpleNamespace(timestep=.002)),
                                  data=SimpleNamespace(time=0.), size=[], scene='home', catalog={},
                                  magnet=None, whiteboard=None)
            obs = unittest.mock.Mock()
            obs.start.return_value = obs
            obs.observe.side_effect = [observation([1, 1, 1, 1], 0., True),
                                       observation([1, 1, 1, 0], .084)]
            obs.observe_final.return_value = observation([0, 1, 1, 0], .10)
            identity = dict(checkpoint='test', task='H09', trial=0, max_control_steps=9000)
            with patch('formal_scoring.bindings', return_value=(module, lambda _: obs, sources)):
                tap = LiveScorer(env, None, root, identity)
                for _ in range(50):
                    tap.capture_step()
                report = tap.finish('manual', dict(status='REVIEW'))
            self.assertEqual(report['samples'], 3)
            self.assertEqual(compact(report)['phases'], [False, True, True, False])
            self.assertAlmostEqual(compact(report)['official_score'], 400/7)
            episode = read(root/'observations.jsonl')
            self.assertEqual(replay(episode), report['runtime_snapshot'])
            with self.assertRaises(ValueError):
                replay(dict(episode, sources={}))
            with tempfile.TemporaryDirectory() as out:
                result = Path(out)/'new'
                subprocess.run([sys.executable, '-I', '-B', str(HERE.parents[1]/'tools/score.py'),
                                '--suite', 'main', '--input', tmp, '--output', str(result)],
                               check=True, stdout=subprocess.PIPE)
                row = json.loads((result/'scores.jsonl').read_text())
                self.assertEqual(row['task_id'], 'H10')
                self.assertEqual(row['runtime_evidence']['snapshot'], report['runtime_snapshot'])
                self.assertEqual(read(result/'verification.json')['protocol'], PROTOCOL)

    def test_live_hold_boundaries(self):
        # Exercise the installed observer's duration and completion logic.
        # Supply synthetic predicates and inspect the observation before aggregation.
        def run(cls, physical, steps, required, drop):
            task, scene = ('I01', 'factory') if physical == 'factory' else ('H01', 'home')
            obj = object.__new__(cls)
            data = SimpleNamespace(time=2., qpos=[], qvel=[], ctrl=[])
            obj.__dict__.update(
                started=True, task_id=task, d=data, _last_observe=None, _last_capture=None,
                _system_error=None, thresholds=dict(sample_hz=20, hold_s=required),
                _file_source_bounds=None, object_candidates=[], objects=[], _neighbors=[], pelvis=-1,
                _durations={}, _terminal_durations={}, _completed={}, _rubric={}, _r10_cart=None,
                rules=[dict(kind='hold', retain=True)], unavailable={}, events={}, constraints_ok=True,
                _robot_path=0., _capture_calls=0, _max_capture_dt=0., _contact_scope={},
                constraint_evidence={}, _region_provenance={}, _largest_collision=None)
            obj.start = lambda: obj
            obj.capture_step = obj._ensure_support_contacts = lambda: None
            obj._select_scoring_object = lambda dt: None
            obj._evaluate = obj._terminal_evaluate = lambda rule: (step != drop, {})
            env = SimpleNamespace(task=dict(id=task), model=SimpleNamespace(opt=SimpleNamespace(timestep=.002)),
                                  data=data, size=[], scene=scene, catalog={}, magnet=None, whiteboard=None)
            step = 0
            with tempfile.TemporaryDirectory() as tmp, patch('formal_scoring.PhaseScorer') as scorer, \
                    patch('formal_scoring.bindings', return_value=(None, lambda _: obj, {})) as load:
                scorer.return_value.sealed = None
                live = LiveScorer(env, None, Path(tmp), dict(max_control_steps=9000))
                with live.stream:
                    load.assert_called_once_with(physical)
                    for step in range(1, steps + 1):
                        data.time += .002
                        live.capture_step()
                    if live.last_step != steps:
                        live._sample(final=True)
                return task + '-01', scorer.return_value.update.call_args.args[0]

        with patch.dict(sys.modules, mujoco=unittest.mock.Mock(), numpy=unittest.mock.Mock(),
                        g1_humanoidbench_cameras=unittest.mock.Mock()):
            for physical in ('main', 'factory'):
                # Avoid caching bindings that imported the stubbed dependencies.
                _, cls, _ = bindings.__wrapped__(physical)
                for steps, required, drop, expected in (
                    (500, 1., None, True), (499, 1., None, False),
                    (75, .15, None, True), (74, .15, None, False),
                    (480, .96, None, True), (480, .960001, None, False),
                    (500, 1., 250, False), (501, 1., 501, False),
                ):
                    with self.subTest(observer=physical, steps=steps, required=required, drop=drop):
                        pid, result = run(cls, physical, steps, required, drop)
                        self.assertEqual(result['phases'][pid]['complete'], expected)
                        self.assertEqual(result['terminal'], expected)
                        if steps == 480:
                            self.assertAlmostEqual(result['metrics']['dt_s'], (480 - 458) / 500)
                        if drop is None:
                            self.assertAlmostEqual(result['terminal_evidence'][pid]['hold_seconds'],
                                                   steps / 500)

    def test_online_review_and_error_denominators(self):
        module, _, _ = bindings()
        base = dict(model='pi05', internal_task='H09', public_task='H10', checkpoint_sha256='weights',
                    trial=10, random_seed=20261201, run='1', initial_state_sha256='reset', scoring_protocol=PROTOCOL)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root/'episode_manifest.json', dict(seed=7367218866017449062, trial=10, task='H09',
                  initial_sha256='reset', checkpoint_sha256='weights'))
            sc = PhaseScorer('H09', 0., module)
            sc.update(observation([1]*4, terminal=True))
            write(root/'stage-score.json', dict(status='SUCCESS', protocol=PROTOCOL, runtime_snapshot=sc.finish(False)))
            for status in ('SUCCESS', 'FAILURE', 'REVIEW', 'INVALID', 'ERROR'):
                row = dict(base, status=status, online_status=status)
                apply_stage_score(row, root)
                summary, = grouped_summary([row])['groups']
                if status in ('ERROR', 'INVALID'):
                    self.assertEqual(row['status'], status)
                    self.assertIsNone(summary['ps'])
                    self.assertEqual(summary['sr'], 0.)
                else:
                    self.assertEqual(row['online_status'], status)
                    self.assertEqual(row['status'], 'SUCCESS')
                    self.assertEqual(summary['sr'], 100.)
                    self.assertAlmostEqual(summary['ps'], 100.)
                    self.assertEqual(summary['stage_rates'], [100.]*4)
            row = dict(base, status='SUCCESS', random_seed=1)
            apply_stage_score(row, root)
            self.assertEqual(row['status'], 'ERROR')
            (root/'stage-score.json').unlink()
            row = dict(base, status='SUCCESS')
            apply_stage_score(row, root)
            self.assertEqual(row['status'], 'ERROR')
            legacy = dict(row, scoring_protocol=None, status='SUCCESS')
            self.assertEqual(len(grouped_summary([row, legacy])['groups']), 2)
