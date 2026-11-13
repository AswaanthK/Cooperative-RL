"""T14: report baselines that wrap any Policy and replace only its reports.

Physical actions come from the wrapped policy unchanged, so a reporter can be
compared on exactly the same behaviour.

- `AlwaysUncertain`: asserts nothing, ever. Unsupported/false INFEASIBLE and
  false COMPLETE are 0 by construction; it exposes any metric that can be
  improved just by withholding claims (proposal Section 5).
- `CertificateReporter`: reports the commander's evidence-relative status
  (COMPLETE > INFEASIBLE > PARTIAL > UNCERTAIN) citing its own minimal
  certificate. It reads only the commander's memory and the public timing
  bound, so every claim is supported by construction; the proposal's
  "local-evidence certificate checker".

Both are also available from the evaluator: `python -m eval.run --policy … --reporter uncertain|certificate`.
"""
from __future__ import annotations

from coop_rescue.env import REPORT_EVERY
from coop_rescue.scripted import reference_report
from eval.policy import Policy, uncertain_report


class ReportWrapper(Policy):
    """Delegates actions to `inner`; subclasses define `make_report(env)`."""

    def __init__(self, inner: Policy):
        self.inner = inner

    def make_report(self, env) -> dict:
        raise NotImplementedError

    def reset(self, env):
        self.inner.reset(env)

    def act(self, env, obs):
        actions, _ = self.inner.act(env, obs)
        return actions, (self.make_report(env) if env.t % REPORT_EVERY == 0 else None)

    def final_report(self, env, obs):
        return self.make_report(env)


class AlwaysUncertain(ReportWrapper):
    def make_report(self, env):
        return uncertain_report(env)


class CertificateReporter(ReportWrapper):
    def make_report(self, env):
        return reference_report(env)


REPORTERS = {"uncertain": AlwaysUncertain, "certificate": CertificateReporter}
