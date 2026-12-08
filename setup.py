"""Include the GIMA benchmark configuration at its expected relative path."""
from pathlib import Path
from setuptools import setup
from setuptools.command.build_py import build_py


class BuildPy(build_py):
    def run(self):
        super().run()
        self.copy_file("src/paper_config.json", str(Path(self.build_lib) / "paper_config.json"))

    def get_outputs(self, include_bytecode=1):
        return super().get_outputs(include_bytecode) + [str(Path(self.build_lib) / "paper_config.json")]


setup(cmdclass={"build_py": BuildPy})
