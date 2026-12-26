"""Offline examples of the compiler's singular and plural output formats."""

import pytest

from edgetpu_compiler_log_parser import EdgeTPUCompilerLogParser, get_KiB_size


HEADER = """Edge TPU Compiler version 16.0.384591198
Started a compilation timeout timer of 180 seconds.

Model compiled successfully in 1179 ms.

"""
MODEL = """Input model: models/efficientnet-M.tflite
Input size: 7.46MiB
Output model: result/efficientnet-M_edgetpu.tflite
Output size: 8.65MiB
On-chip memory used for caching model parameters: 7.41MiB
On-chip memory remaining for caching model parameters: 768.00B
Off-chip memory used for streaming uncached model parameters: 993.81KiB
Number of Edge TPU subgraphs: 1
Total number of operations: 86
Operation log: result/efficientnet-M_edgetpu.log
See the operation log file for individual operation details.
"""
LOG = HEADER + MODEL + "Compilation child process completed within timeout period.\n"


@pytest.mark.parametrize("log", [LOG, LOG.replace("\n", "\r\n").encode("utf-8-sig")])
def test_single_model_public_record(log):
    parser = EdgeTPUCompilerLogParser(log)
    assert parser.compiler_version == "16.0.384591198"
    assert parser.compile_time == "1179ms"
    assert parser.compile_infos == {
        "compiler_version": "16.0.384591198",
        "compile_time": "1179ms",
        "compiled_infos": [{
            "input_model": "models/efficientnet-M.tflite",
            "input_size": 7639.04,
            "output_model": "result/efficientnet-M_edgetpu.tflite",
            "output_size": 8857.6,
            "on_chip_memory_used": 7587.84,
            "on_chip_memory_remaining": 0.75,
            "off_chip_memory_used": 993.81,
            "num_of_edge_tpu_subgraphs": 1,
            "total_num_of_operations": 86,
            "operation_log": "result/efficientnet-M_edgetpu.log",
        }],
        "executable_space": 603.41,
    }
    assert parser.get_compiled_infos() is parser.compile_infos["compiled_infos"]
    assert parser.get_executable_space() == 603.41
    parser.parse_log()
    assert len(parser.get_compiled_infos()) == 1


def test_co_compilation_keeps_repeated_models_and_uses_only_last_remaining():
    header = "warning: timeout changed\n\n" + HEADER.replace("Model ", "Models ")
    short = """  Input   model : C:/my models/dummy.tflite
On-chip memory used for caching model parameters: 32 KiB
On-chip memory remaining for caching model parameters: 500 KiB
"""
    long = MODEL.replace("7.41MiB", "6 MiB").replace(
        "Operation log:", "\nWarning: some operations run on CPU.\n\n Operation log :"
    )
    parser = EdgeTPUCompilerLogParser(header + short + short + long)
    first, second, third = parser.get_compiled_infos()
    assert first == second
    assert first["input_model"] == "C:/my models/dummy.tflite"
    assert "output_model" not in first
    assert third["operation_log"] == "result/efficientnet-M_edgetpu.log"
    assert parser.compile_time == "1179ms"
    assert parser.get_executable_space() == 1983.25
    assert parser.parse_log_line(parser.find_starts()[0]) == first


def test_no_timeout_line_and_single_digit_time():
    parser = EdgeTPUCompilerLogParser(
        "Edge TPU Compiler version 15.0.1\nModel compiled successfully in 7ms.\n" + MODEL
    )
    assert parser.compile_time == "7ms"


@pytest.mark.parametrize("text, expected", [
    ("Input size: 512.00B", 0.5),
    ("0 B", 0.0),
    ("1024B", 1.0),
    ("  10.25 KiB  ", 10.25),
    ("Size: 1.5MiB", 1536.0),
])
def test_size_units_in_kib(text, expected):
    assert get_KiB_size(text) == expected


@pytest.mark.parametrize("text", ["", "-2.5MiB", "1.2.3B", "1.0MiB extra", "512", "NaN KiB"])
def test_invalid_size(text):
    with pytest.raises(ValueError, match="byte size"):
        get_KiB_size(text)


def test_non_text_size():
    with pytest.raises(TypeError, match="string"):
        get_KiB_size(None)


def test_unknown_unit_keeps_runtime_error_and_names_the_field():
    with pytest.raises(RuntimeError, match="Input size.*unknown byte unit.*GB"):
        EdgeTPUCompilerLogParser(LOG.replace("7.46MiB", "1.0GB"))


@pytest.mark.parametrize("log, message", [
    ("", "compiler version"),
    ("Compilation failed", "compiler version"),
    (HEADER, "Input model"),
    (HEADER.splitlines()[0] + "\n" + MODEL, "compile time"),
    (LOG.replace("1179 ms", "unknown"), "compile time"),
    (LOG.replace("models/efficientnet-M.tflite", ""), "Empty Input model"),
    (LOG.replace("86", "-1"), "Total number of operations"),
    (LOG.replace("subgraphs: 1", "subgraphs: 1.5"), "subgraphs"),
    (LOG.replace("7.41MiB", "garbage"), "On-chip memory used"),
    (LOG.replace("7.41MiB", "error: 1KiB"), "On-chip memory used"),
    (LOG + "Input size: 3KiB\n", "Duplicate Input size"),
    (HEADER + "Input model: bad.tflite\n" + MODEL, "on_chip_memory_used"),
    (LOG.split("On-chip memory remaining")[0], "on_chip_memory_remaining"),
])
def test_malformed_logs_are_rejected_with_context(log, message):
    with pytest.raises(ValueError, match=message):
        EdgeTPUCompilerLogParser(log)


def test_invalid_log_types_and_encoding():
    with pytest.raises(TypeError, match="UTF-8 bytes"):
        EdgeTPUCompilerLogParser(None)
    with pytest.raises(UnicodeDecodeError):
        EdgeTPUCompilerLogParser(b"\xff")
