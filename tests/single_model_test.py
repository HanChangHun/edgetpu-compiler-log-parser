import os
import subprocess
import unittest
from tempfile import TemporaryDirectory

from edgetpu_compiler_log_parser import EdgeTPUCompilerLogParser


@unittest.skipUnless(
    os.environ.get("RUN_EDGETPU_COMPILER_TESTS") == "1",
    "Requires edgetpu_compiler and local TFLite models",
)
class TestSingleModel(unittest.TestCase):
    def test(self):
        model_path = "tests/model/mobilenet_v2_1.0_224_inat_bird_quant.tflite"
        models = [model_path]
        with TemporaryDirectory() as out_dir:
            result = subprocess.check_output(["edgetpu_compiler", "-a", "-o", out_dir, *models])
            parsed = EdgeTPUCompilerLogParser(result).get_compiled_infos()
        self.assertEqual([info["input_model"] for info in parsed], models)


if __name__ == "__main__":
    unittest.main()
