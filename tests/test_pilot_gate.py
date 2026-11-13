"""T16: the pilot-gate report runs and flags missing baselines as provisional."""
from analysis.pilot_gate import main


def test_pilot_gate_smoke(tmp_path):
    out = tmp_path / "gate.md"
    summary = main(["--limit", "6", "--no-references", "--out", str(out)])
    text = out.read_text(encoding="utf-8")
    assert "Verdict" in text and "oracle_policy:OraclePolicy" in text
    assert summary["gate1_hits"] == []  # the privileged oracle never counts toward Gate 1
    if summary["missing"]:
        assert summary["provisional"] and "PROVISIONAL" in text
