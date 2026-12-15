
import logging
import sys

from orchestration.orchestrator import Orchestrator


def configure_console_encoding():
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="backslashreplace")


def configure_logging():

    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | %(levelname)s | "
            "%(name)s | %(message)s"
        ),
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(
                "pipeline.log",
                encoding="utf-8"
            )
        ],
        force=True
    )


def main():

    configure_console_encoding()
    configure_logging()

    orchestrator = Orchestrator()

    success = orchestrator.run()

    if not success:
        raise SystemExit(1)

    raise SystemExit(0)


if __name__ == "__main__":
    main()
