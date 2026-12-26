"""Parse successful edgetpu_compiler output, with all memory sizes in KiB."""

import math
import re
from typing import Union


# Kept for callers that imported it. Model sections have no fixed line count.
SINGLE_LOG_LINE_NUM = 11
_SRAM_KIB = 8192
_VERSION = re.compile(r"Edge\s+TPU\s+Compiler\s+version(?:\s*:\s*|\s+)(\d+(?:\.\d+)*)")
_DURATION = re.compile(r"Models?\s+compiled\s+successfully\s+in\s+(\d+(?:\.\d+)?)\s*ms\.?")
_SIZE = re.compile(r"(\d+(?:\.\d+)?)\s*([A-Za-z]+)")
_TO_KIB = {"B": 1 / 1024, "KiB": 1, "MiB": 1024}


def get_KiB_size(line: str) -> float:
    """Convert a compiler size field or bare value to KiB."""
    if not isinstance(line, str):
        raise TypeError("Byte size must be a string")
    return _size_in_kib(line.split(":", 1)[-1].strip())


def _size_in_kib(value: str) -> float:
    match = _SIZE.fullmatch(value)
    if not match:
        raise ValueError(f"Invalid byte size: {value!r}")
    number, unit = match.groups()
    if unit not in _TO_KIB:
        raise RuntimeError(f"unknown byte unit: {unit}")
    size = float(number) * _TO_KIB[unit]
    if not math.isfinite(size):
        raise ValueError(f"Invalid byte size: {value!r}")
    return size


def _count(value: str) -> int:
    if not value.isdecimal():
        raise ValueError(f"Expected a non-negative integer, got {value!r}")
    return int(value)


_FIELDS = {
    "Input model": ("input_model", str),
    "Input size": ("input_size", _size_in_kib),
    "Output model": ("output_model", str),
    "Output size": ("output_size", _size_in_kib),
    "On-chip memory used for caching model parameters": ("on_chip_memory_used", _size_in_kib),
    "On-chip memory remaining for caching model parameters": (
        "on_chip_memory_remaining", _size_in_kib
    ),
    "Off-chip memory used for streaming uncached model parameters": (
        "off_chip_memory_used", _size_in_kib
    ),
    "Number of Edge TPU subgraphs": ("num_of_edge_tpu_subgraphs", _count),
    "Total number of operations": ("total_num_of_operations", _count),
    "Operation log": ("operation_log", str),
}


def _field(line: str):
    label, separator, value = line.partition(":")
    return " ".join(label.split()) if separator else "", value.strip()


class EdgeTPUCompilerLogParser:
    def __init__(self, log: Union[str, bytes]):
        self.log = log
        self.compile_infos = {
            "compiler_version": None,
            "compile_time": None,
            "compiled_infos": [],
            "executable_space": 0,
        }
        self.parse_log()

    def get_compiled_infos(self):
        return self.compile_infos["compiled_infos"]

    def parse_log(self):
        self.decode_log()
        self.log_lines = self.log.lstrip("\ufeff").splitlines()
        self.parse_compiler_version()
        self.parse_compile_time()
        starts = self.find_starts()
        if not starts:
            raise ValueError("No Input model sections in compiler log")
        self.get_compiled_infos().clear()
        self.parse_log_lines(starts)
        self.calculate_executable_space()

    def decode_log(self):
        if isinstance(self.log, bytes):
            self.log = self.log.decode("utf-8")
        elif not isinstance(self.log, str):
            raise TypeError("Compiler log must be a string or UTF-8 bytes")

    def _header_value(self, pattern, name):
        for line in self.log_lines:
            match = pattern.fullmatch(line.strip())
            if match:
                return match.group(1)
        raise ValueError(f"Missing or invalid {name} in compiler log")

    def parse_compiler_version(self):
        self.compiler_version = self._header_value(_VERSION, "compiler version")
        self.compile_infos["compiler_version"] = self.compiler_version

    def parse_compile_time(self):
        self.compile_time = self._header_value(_DURATION, "compile time") + "ms"
        self.compile_infos["compile_time"] = self.compile_time

    def find_starts(self):
        return [i for i, line in enumerate(self.log_lines) if _field(line)[0] == "Input model"]

    def parse_log_lines(self, starts):
        for start in starts:
            self.add_compile_info(self.parse_log_line(start))

    def parse_log_line(self, start):
        """Read exactly one model, including fields after optional diagnostics."""
        info = {}
        for i in range(start, len(self.log_lines)):
            label, value = _field(self.log_lines[i])
            if i != start and label == "Input model":
                break
            if label not in _FIELDS:
                continue
            key, convert = _FIELDS[label]
            if key in info:
                raise ValueError(f"Duplicate {label} on line {i + 1}")
            if not value:
                raise ValueError(f"Empty {label} on line {i + 1}")
            try:
                info[key] = convert(value)
            except (ValueError, RuntimeError) as error:
                raise type(error)(f"{label} on line {i + 1}: {error}") from error
        if "on_chip_memory_used" not in info:
            raise ValueError(f"Missing on_chip_memory_used for model on line {start + 1}")
        return info

    def add_compile_info(self, compile_info):
        self.get_compiled_infos().append(compile_info)

    def calculate_executable_space(self):
        models = self.get_compiled_infos()
        if not models or "on_chip_memory_remaining" not in models[-1]:
            raise ValueError("Missing on_chip_memory_remaining for the last model")
        # Each model reports its own usage, but remaining space is cumulative.
        used = sum(model["on_chip_memory_used"] for model in models)
        remaining = models[-1]["on_chip_memory_remaining"]
        self.compile_infos["executable_space"] = round(_SRAM_KIB - (remaining + used), 2)

    def get_executable_space(self):
        return self.compile_infos["executable_space"]
