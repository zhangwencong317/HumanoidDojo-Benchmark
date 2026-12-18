"""Read-only Main leaderboard observer. The online monitor still controls stopping."""
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

from core import write

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'extensions/scoring/python'))
from leaderboard import PROTOCOL, PhaseScorer, bindings, compact, sample_step, verdict


class _HoldSeconds(dict):
    """Keep accumulated phase and terminal holds on the 500 Hz physics grid."""

    def __setitem__(self, phase, seconds):
        # Repeated 0.002 s increments can leave an exact hold just below
        # its threshold. Only remove roundoff close to a whole physics tick.
        if math.isfinite(seconds):
            on_grid = round(seconds * 500) / 500
            if abs(seconds - on_grid) < 1e-9:
                seconds = on_grid
        super().__setitem__(phase, seconds)


class LiveScorer:
    protocol = PROTOCOL
    schema = 'humanoiddojo-main-leaderboard-v1'

    def __init__(self, env, scoring_dir, root, identity):
        self.root, self.identity = Path(root), identity
        if abs(env.model.opt.timestep - .002) > 1e-10:
            raise ValueError('Leaderboard sampling requires 500 Hz physics')
        self.deadline = identity['max_control_steps'] * 10
        self.task = env.task['id']
        physical = 'cart' if self.task == 'R10' else 'main'
        if env.scene == 'factory' and self.task in ('I01', 'I02', 'I03'):
            physical = 'factory'
        scoring, observer, self.sources = bindings(physical)
        view = SimpleNamespace(model=env.model, data=env.data, task=env.task, size=env.size,
                               scene=env.scene, catalog=env.catalog, contact_information_scope='all',
                               magnet=env.magnet, whiteboard=env.whiteboard)
        self.observer = observer(view).start()
        # Both observers initialize empty hold counters in start(). Keep this
        # correction local to Main without editing the frozen archive scorer.
        self.observer._durations = _HoldSeconds()
        self.observer._terminal_durations = _HoldSeconds()
        self.origin = float(env.data.time)
        self.scorer = PhaseScorer(self.task, self.origin, scoring)
        self.step = self.samples = 0
        self.last_step = -1
        self.stream = (self.root/'stage-events.jsonl').open('x')
        try:
            self._sample()
        except BaseException:
            self.stream.close()
            raise

    def _sample(self, final=False):
        if self.scorer.sealed is not None:
            return
        self.observer.capture_step()
        observation = self.observer.observe_final() if final else self.observer.observe()
        self.stream.write(json.dumps(observation, ensure_ascii=False, allow_nan=False)+'\n')
        self.scorer.update(observation)
        self.last_step = self.step
        self.samples += 1

    def capture_step(self):
        self.step += 1
        if self.step == sample_step(self.samples):
            self._sample(final=self.step == self.deadline)

    def finish(self, reason, outcome):
        if self.step != self.last_step:
            self._sample(final=True)
        self.stream.close()
        at_deadline = self.step >= self.deadline
        snapshot = self.scorer.finish(at_deadline)
        mapping = json.loads((ROOT/'benchmark/manifests/task-numbering.json').read_text())
        episode = dict(episode_id='/'.join(str(self.identity[k]) for k in ('checkpoint', 'task', 'trial')),
                       protocol=PROTOCOL, task_id=self.task, numbering_version=mapping['runtime_version'],
                       start_sim_time=self.origin, at_deadline=at_deadline, sources=self.sources,
                       finish_reason=snapshot['finish_reason'])
        # Copy the recorded observations without retaining a second trace in memory.
        with (self.root/'observations.jsonl').open('x') as out, (self.root/'stage-events.jsonl').open() as events:
            out.write(json.dumps(episode)[:-1]+', "observations": [')
            for i, line in enumerate(events):
                out.write((',' if i else '')+line.rstrip())
            out.write(']}\n')
        report = dict(schema=self.schema, protocol=PROTOCOL,
                      status=verdict(snapshot), runtime_snapshot=snapshot, sources=self.sources,
                      samples=self.samples, scored_step=self.last_step, captured_physics_steps=self.step,
                      measurement_hz=12, stop_reason=reason, online_status=outcome.get('status'),
                      evidence='observations.jsonl', event_stream='stage-events.jsonl', formal_baseline=False)
        write(self.root/'stage-score.json', report)
        return report
