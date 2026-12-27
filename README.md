# Edge TPU compiler log parser

Read model paths, operation counts and memory usage in KiB from a successful `edgetpu_compiler` run.

Install with `python -m pip install .` on Python 3.7–3.9. Save the full compiler output as `compiler.txt`, including the version and compile time.

```python
from pathlib import Path
from edgetpu_compiler_log_parser import EdgeTPUCompilerLogParser

parser = EdgeTPUCompilerLogParser(Path("compiler.txt").read_bytes())
print(parser.get_compiled_infos())
```

[Two-model example, output fields and tests](docs/README-details.md)
