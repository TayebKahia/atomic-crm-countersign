import io
import json
import logging

from countersign_detector.logging import configure_logging


def test_each_log_line_is_one_json_object_with_its_extra_fields() -> None:
    stream = io.StringIO()
    configure_logging("INFO", stream)

    logging.getLogger("countersign_detector.test").info("notes written", extra={"count": 3})

    line = json.loads(stream.getvalue().strip())
    assert line["message"] == "notes written"
    assert line["level"] == "INFO"
    assert line["count"] == 3
    assert "timestamp" in line


def test_an_exception_is_logged_by_type_without_its_message() -> None:
    stream = io.StringIO()
    configure_logging("INFO", stream)

    note_text = "secret note text"
    try:
        raise ValueError(note_text)
    except ValueError:
        logging.getLogger("countersign_detector.test").exception("parse failed")

    line = json.loads(stream.getvalue().strip())
    assert "ValueError" in line["exception"]
    assert note_text not in stream.getvalue()
