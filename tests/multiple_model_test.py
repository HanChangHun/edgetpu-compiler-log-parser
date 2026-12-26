import os
import subprocess
import unittest
from tempfile import TemporaryDirectory

from edgetpu_compiler_log_parser import EdgeTPUCompilerLogParser


@unittest.skipUnless(
    os.environ.get("RUN_EDGETPU_COMPILER_TESTS") == "1",
    "Requires edgetpu_compiler and local TFLite models",
)
class TestMultipleModel(unittest.TestCase):
    def test(self):
        model_path1 = "tests/model/mobilenet_v2_1.0_224_inat_bird_quant.tflite"
        model_path2 = "tests/model/efficientnet-edgetpu-M_quant.tflite"
        model_path3 = "tests/model/dummy.tflite"
        models = [model_path1, model_path2, model_path3, model_path3, model_path3]
        with TemporaryDirectory() as out_dir:
            result = subprocess.check_output(["edgetpu_compiler", "-a", "-o", out_dir, *models])
            parsed = EdgeTPUCompilerLogParser(result).get_compiled_infos()
        self.assertEqual([info["input_model"] for info in parsed], models)


if __name__ == "__main__":
    unittest.main()
