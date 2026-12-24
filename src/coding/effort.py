"""One local decision per actor turn. No extra inference or prompt content."""
from collections import Counter

from .allocation import family


class EffortPolicy:
    def __init__(self, harness):
        self.harness = harness
        self.settings = harness.config.get('dynamic_reasoning', {})
        self.limit = self.settings.get('max_high_turns', 4)
        if type(self.limit) is not int or self.limit < 0:
            raise ValueError('max_high_turns must be a nonnegative integer')
        self.high_used = 0
        self.last = {}
        self.counts = Counter()
        self.consumed = {}
        self.diagnosed = {}
        self.truncated = set()

    def snapshot(self):
        return dict(actors=dict(self.last), turns=dict(self.counts),
                    automatic_high=self.high_used, high_limit=self.limit,
                    truncated_actors=sorted(self.truncated))

    def downshift(self, actor, exc, turns_left):
        """One shared recovery. Discard the entire incomplete action."""
        from .model import OutputBudgetExceeded
        h = self.harness
        if (not isinstance(exc, OutputBudgetExceeded) or self.truncated or turns_left <= 0
                or not self.settings.get('enabled',True) or self.last.get(actor,{}).get('reason') == 'operator'
                or h.config.get('output_recovery') or h.control.expired()
                or getattr(h.model,'reasoning_meta',{}).get('mandatory')
                or not (exc.details.get('reasoning_tokens') or 0)
                or not exc.details.get('reasoning_config')
                or exc.details['reasoning_config'].get('enabled') is False):
            return False
        self.truncated.add(actor)
        h.supervisor.event(actor, 'effort-downshift', 'Discard truncated output and continue at low effort')
        return True

    def _pressure(self, actor):
        h = self.harness
        budget = h.token_budget
        remaining = budget.packet()['remaining']
        calls = None
        if budget.call_limit:
            calls = (budget.call_limit - budget.main_calls - budget.aux_calls
                     if actor == 'main' else budget.auxiliary_left)
        if actor != 'main':
            remaining -= budget.token_floor
        if remaining <= max(8192, budget.limit // 8) or (calls is not None and calls <= 2):
            return True
        if h.config.get('backend') == 'openrouter':
            usd = float(h.config.get('max_cost_usd', .1))
            left = usd - getattr(h.model,'cost',0) - getattr(h.model,'reserved',0)
            if actor != 'main':
                left -= budget.usd_floor
            output_bound = min(8192, int(h.config.get('max_output_tokens',8192)))
            extra = max(0, output_bound - 1536) * float(h.config.get('max_output_usd_per_million',2)) / 1e6
            if left <= usd / 8 + extra:
                return True
        return False

    def choose(self, actor, mode, packet, *, manual, profile='auto', fallback='low',
               failures=0, stalled=0, gap=False, diagnosis=False):
        h = self.harness
        forced = manual in ('low', 'medium', 'high')
        if forced:
            level, reason = manual, 'operator'
        elif not self.settings.get('enabled', True):
            level, reason = (profile if profile != 'auto' else fallback), 'legacy'
        else:
            actions = h.supervisor.agents[actor]['actions']
            level, reason = self.suggest(mode, packet, actions, failures, stalled, gap, diagnosis)
            fault = packet.get('active_failure') or {}
            signal = (fault.get('evidence_id') if fault.get('status') == 'observed_failure'
                      else actions[-1].get('evidence') if actions else None)
            key = (signal, h.control.version(actor))
            if profile in ('low','medium','high') and reason not in ('recheck','verified','diagnosis'):
                level, reason = profile, 'profile'
            # Binary cloud thinking can leave no room for a tool call. Spend
            # at most one thinking turn on the same error with a small cap.
            if (h.config.get('backend') == 'openrouter'
                    and int(h.config.get('max_output_tokens',8192)) <= 2048
                    and not getattr(h.model,'reasoning_meta',{}).get('supported_efforts')
                    and fault.get('status') == 'observed_failure'
                    and self.diagnosed.get(actor) == key):
                level, reason = 'low', 'action_room'
            if actor in self.truncated:
                level, reason = 'low', 'truncated_output'
            elif getattr(h.model,'reasoning_supported',True) is False:
                level, reason = 'low', 'unsupported'
            elif level != 'low' and self._pressure(actor):
                level, reason = 'low', 'budget'
            if level == 'high':
                # Acquire synchronously inside the generation slot. Siblings
                # cannot spend the same ticket. Hold one back for integration.
                if self.high_used >= self.limit - int(actor != 'main'):
                    level, reason = 'medium', 'high_limit'
                elif self.consumed.get(actor) == key or self.last.get(actor,{}).get('level') == 'high':
                    level, reason = 'medium', 'cooldown'
                else:
                    self.consumed[actor] = key
                    self.high_used += 1
            if level != 'low' and fault.get('status') == 'observed_failure':
                self.diagnosed[actor] = key
        self.counts[level] += 1
        state = dict(level=level, reason=reason, mode=mode)
        if state != self.last.get(actor):
            self.last[actor] = state
            h.supervisor.event(actor, 'effort-choice', reason, level=level, mode=mode,
                               automatic_high=self.high_used)
        return level

    @staticmethod
    def suggest(mode, packet, actions, failures, stalled, gap, diagnosis):
        fault = packet.get('active_failure') or {}
        current = fault.get('status') == 'observed_failure'
        last = actions[-1] if actions else {}
        if diagnosis:
            return 'low', 'diagnosis'
        if packet.get('verified') and not (current or gap or packet.get('pending_proposals')
                                            or packet.get('missing_checks')):
            return 'low', 'verified'
        if not current and last.get('ok') and last.get('tool') in ('write','edit','accept'):
            return 'low', 'recheck'
        if current and fault.get('tool') == 'check':
            checks = [i for i,a in enumerate(actions) if a['tool']=='check']
            if (len(checks) >= 2 and not actions[checks[-2]]['ok']
                    and actions[checks[-1]].get('signature')
                    and actions[checks[-1]]['signature'] == actions[checks[-2]].get('signature')
                    and any(a['ok'] and a['tool'] in ('write','edit','accept')
                            for a in actions[checks[-2]+1:checks[-1]])):
                return 'high', 'repeated_check'
            if failures >= 2 or stalled >= 2:
                return 'high', 'stalled'
            return 'medium', 'diagnose_check'
        if failures >= 2 or stalled >= 2:
            return 'high', 'stalled'
        if current or gap or packet.get('pending_proposals') or mode in ('repair','integrate'):
            return 'medium', 'reconcile'
        if mode in ('plan','reason','review') or family(packet.get('task','')) == 'proof':
            return 'medium', 'analysis'
        if mode == 'implement' and last.get('tool') in ('read','search','grep') and last.get('ok'):
            return 'medium', 'implementation'
        return 'low', 'routine'
