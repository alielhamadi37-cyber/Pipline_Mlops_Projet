import pipeline


class ReconfigurableStream:
    def __init__(self):
        self.options = None

    def reconfigure(self, *, encoding, errors):
        self.options = {"encoding": encoding, "errors": errors}


def test_pipeline_configures_utf8_console_streams(monkeypatch):
    stdout = ReconfigurableStream()
    stderr = ReconfigurableStream()
    monkeypatch.setattr(pipeline.sys, "stdout", stdout)
    monkeypatch.setattr(pipeline.sys, "stderr", stderr)

    pipeline.configure_console_encoding()

    expected = {"encoding": "utf-8", "errors": "backslashreplace"}
    assert stdout.options == expected
    assert stderr.options == expected
