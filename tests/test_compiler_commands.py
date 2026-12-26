"""Run both opt-in test bodies against a fake compiler, even on a development host."""

from pathlib import Path
from unittest.mock import patch

from tests import multiple_model_test, single_model_test


def test_compiler_invocations_in_isolated_directories():
    for case, count in [(single_model_test.TestSingleModel, 1), (multiple_model_test.TestMultipleModel, 5)]:
        outputs = []

        def compile_models(argv):
            assert argv[:3] == ["edgetpu_compiler", "-a", "-o"]
            folder = Path(argv[3])
            assert folder.is_dir()
            outputs.append(folder)
            models = argv[4:]
            assert len(models) == count
            lines = ["Edge TPU Compiler version 16.0", "Models compiled successfully in 120 ms."]
            for model in models:
                lines += [
                    f"Input model: {model}",
                    "On-chip memory used for caching model parameters: 4KiB",
                    "On-chip memory remaining for caching model parameters: 3MiB",
                ]
            return '\n'.join(lines).encode()

        with patch("subprocess.check_output", side_effect=compile_models):
            case("test").test()
        assert len(outputs) == 1
        assert not outputs[0].exists()
