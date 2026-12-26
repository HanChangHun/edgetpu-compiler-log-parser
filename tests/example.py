from pprint import pprint

import subprocess
from edgetpu_compiler_log_parser import EdgeTPUCompilerLogParser

model_path_1 = "tests/model/efficientnet-edgetpu-M_quant.tflite"
model_path_2 = "tests/model/efficientnet-edgetpu-S_quant.tflite"

if __name__ == "__main__":
    output = subprocess.check_output([
        "edgetpu_compiler", "-a", "-o", "tests/model/compiled", model_path_1, model_path_2,
    ])

    log_parser = EdgeTPUCompilerLogParser(output)
    pprint(log_parser.get_compiled_infos())
