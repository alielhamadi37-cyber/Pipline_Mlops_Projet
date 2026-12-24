import json
import subprocess

from scripts import report_release_timings as timings

RUN_ID = "run_20261224_114353_c7803c3d"


def make_pod(name="new", created="2026-12-24T11:57:16Z", run_id=RUN_ID, ready="True"):
    return {
        "metadata": {
            "name": name,
            "creationTimestamp": created,
            "annotations": {"mlops/run-id": run_id},
        },
        "status": {
            "conditions": [
                {"type": "Ready", "status": ready, "lastTransitionTime": "2026-12-24T11:57:32Z"}
            ],
            "containerStatuses": [
                {"state": {"running": {"startedAt": "2026-12-24T11:57:17Z"}}}
            ],
        },
    }


LOG = (
    "2026-12-24T11:57:21.247457696Z INFO:     Started server process [1]\n"
    "2026-12-24T11:57:28.774813613Z INFO:     Application startup complete.\n"
)


def test_pod_rows_split_the_start_into_consecutive_phases():
    rows = timings.pod_rows(make_pod(), LOG)

    assert [round(seconds, 1) for _, seconds in rows] == [1.0, 4.2, 7.5, 3.2]
    assert round(sum(seconds for _, seconds in rows)) == 16


def test_pod_rows_stop_at_the_first_phase_not_reached():
    assert len(timings.pod_rows(make_pod(ready="False"), LOG)) == 3
    assert len(timings.pod_rows(make_pod(), "")) == 1
    never_started = make_pod()
    never_started["status"] = {}
    assert timings.pod_rows(never_started, "") == []


def test_select_pod_ignores_other_releases_and_takes_the_newest():
    pods = {
        "items": [
            make_pod("older", "2026-12-24T11:00:00Z"),
            make_pod("newest", "2026-12-24T12:00:00Z"),
            make_pod("other-release", "2026-12-24T13:00:00Z", run_id="run_other"),
        ]
    }

    assert timings.select_pod(pods, RUN_ID)["metadata"]["name"] == "newest"
    assert timings.select_pod(pods, "run_unknown") is None


def test_report_is_written_to_the_job_summary(tmp_path, monkeypatch, capsys):
    source = tmp_path / "timings.tsv"
    source.write_text("Image download from GHCR\t116000\nbroken line\n", encoding="utf-8")
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    answers = {"get": json.dumps({"items": [make_pod()]}), "logs": LOG}
    monkeypatch.setattr(timings, "kubectl", lambda *arguments: answers[arguments[0]])

    assert timings.main([str(source), RUN_ID]) == 0

    assert "| Image download from GHCR | 116.0 s |" in capsys.readouterr().out
    assert "Pod: readiness probe accepted" in summary.read_text(encoding="utf-8")


def test_unreachable_cluster_does_not_fail_the_release(tmp_path, monkeypatch, capsys):
    def unreachable(*arguments):
        raise subprocess.TimeoutExpired("kubectl", 30)

    monkeypatch.setattr(timings, "kubectl", unreachable)

    assert timings.main([str(tmp_path / "missing.tsv"), RUN_ID]) == 0
    assert "::warning::" in capsys.readouterr().out
