# Copyright (c) 2026, HUAWEI CORPORATION.  All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import subprocess
import tempfile
import unittest
from pathlib import Path


class DependencyCommandTest(unittest.TestCase):
    def run_script(self, command, *args):
        source = (Path(__file__).resolve().parents[1] / "install_deps.sh").read_text(encoding="utf-8")
        # Load the functions without starting system package installation.
        source = source.rsplit('\nmain "$@"', 1)[0]
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory).resolve() / "dependency_commands.sh"
            script.write_text(source + "\n" + command, encoding="utf-8")
            script.chmod(0o700)
            return subprocess.run(
                [str(script), *args],
                text=True, capture_output=True, timeout=10, check=False,
            )

    def test_install_failure_reports_output_and_preserves_status(self):
        command = """
pip3() {
    if [ "$1" = show ]; then
        return 1
    fi
    printf 'dependency stdout\\n'
    printf 'dependency stderr\\n' >&2
    return "$FAILURE_CODE"
}
FAILURE_CODE="$1"
install_py_pkg example-package 1.0
printf 'INSTALL_CONTINUED\\n'
"""
        for code in (1, 7, 127):
            with self.subTest(code=code):
                result = self.run_script(command, str(code))
                self.assertEqual(result.returncode, code)
                self.assertIn("Failed command: pip3 install example-package", result.stdout)
                self.assertIn("dependency stdout", result.stdout)
                self.assertIn("dependency stderr", result.stdout)
                self.assertIn(f"Exit code: {code}", result.stdout)
                self.assertNotIn("INSTALL_CONTINUED", result.stdout)

    def test_success_preserves_arguments_and_continues(self):
        command = """
check_args() {
    [ "$#" -eq 2 ] && [ "$1" = "path with spaces" ] && [ "$2" = "owner's package" ]
}
run_command check_args "path with spaces" "owner's package"
printf 'INSTALL_CONTINUED\\n'
"""
        result = self.run_script(command)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("INSTALL_CONTINUED", result.stdout)
        self.assertNotIn("Command execution failed!", result.stdout)


if __name__ == "__main__":
    unittest.main()
