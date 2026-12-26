# edgetpu-compiler-log-parser

Parse the result of edgetpu_compiler!

## Build (Optional)

```sh
python -m build
```

## Install

```sh
python3 -m pip install -e .
```

```sh
python3 -m pip install --upgrade --user \
    --index-url http://192.168.0.5:3141/chun/stable \
    --trusted-host 192.168.0.5 \
    edgetpu_compiler_log_parser
```

## Example

The example requires `edgetpu_compiler` and two local TFLite models.
Place them at the paths below and create `tests/model/compiled/` before running
[the example](tests/example.py). The repository does not include the models.

```python
# tests/example.py
from pprint import pprint

import subprocess
from edgetpu_compiler_log_parser import EdgeTPUCompilerLogParser

model_path_1 = "tests/model/efficientnet-edgetpu-M_quant.tflite"
model_path_2 = "tests/model/efficientnet-edgetpu-S_quant.tflite"

if __name__ == "__main__":
    cmd = "edgetpu_compiler -a -o tests/model/compiled "
    cmd += model_path_1 + " "
    cmd += model_path_2 + " "

    output = subprocess.check_output(cmd, shell=True)

    log_parser = EdgeTPUCompilerLogParser(output)
    pprint(log_parser.get_compiled_infos())
```

```sh
python3 tests/example.py
```

`EdgeTPUCompilerLogParser` accepts text or UTF-8 bytes. `get_compiled_infos()`
returns the records in compiler order, including repeated input models.
All sizes and `get_executable_space()` are in KiB. Executable space is 8192 KiB
minus the sum of the models' on-chip usage and the last model's remaining space.
The full `log_parser.compile_infos` dictionary looks like this.

```json
{
  "compile_time": "2037ms",
  "compiled_infos": [
    {
      "input_model": "tests/model/efficientnet-edgetpu-M_quant.tflite",
      "input_size": 7639.04,
      "num_of_edge_tpu_subgraphs": 1,
      "off_chip_memory_used": 4259.84,
      "on_chip_memory_remaining": 0.0,
      "on_chip_memory_used": 4311.04,
      "operation_log": "efficientnet-edgetpu-M_quant_edgetpu.log",
      "output_model": "efficientnet-edgetpu-M_quant_edgetpu.tflite",
      "output_size": 8847.36,
      "total_num_of_operations": 86
    },
    {
      "input_model": "tests/model/efficientnet-edgetpu-S_quant.tflite",
      "input_size": 6000.64,
      "num_of_edge_tpu_subgraphs": 1,
      "off_chip_memory_used": 3450.88,
      "on_chip_memory_remaining": 0.0,
      "on_chip_memory_used": 3276.8,
      "operation_log": "efficientnet-edgetpu-S_quant_edgetpu.log",
      "output_model": "efficientnet-edgetpu-S_quant_edgetpu.tflite",
      "output_size": 6952.96,
      "total_num_of_operations": 66
    }
  ],
  "compiler_version": "16.0.384591198",
  "executable_space": 604.16
}
```

The parser expects the compiler version, a successful compilation time, and
at least one `Input model` section. Every model needs its on-chip usage and
the last model needs the remaining space. Other fields are included when
present. Malformed values and missing required fields raise `ValueError`.
Unsupported size units raise `RuntimeError`. Supported units are B, KiB and MiB.

## Tests

Run `python -B -m pytest -p no:cacheprovider` from the project root for the
offline tests. To include the original compiler integration tests, set
`RUN_EDGETPU_COMPILER_TESTS=1` with the compiler installed, the local models
listed in `tests/*_model_test.py` in place, and `tests/model/compiled/` available.
