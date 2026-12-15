# mvGPT as a package, which pip install -e . installs from this folder, as it is, so that each script and test
# imports it as mvgpt: the model and what it needs in mvgpt/, and the scripts of train/, evaluate/ and serve/ as
# mvgpt.train, mvgpt.evaluate and mvgpt.serve. It builds the C++ BPE tokenizer too, as mvgpt.bpe, which
#   python setup.py build_ext --inplace
# builds again on its own, into mvgpt/. SANITIZE=thread (or address) builds it with that sanitizer's checks in it,
# to run under the sanitizer.
import os

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

sanitize = [f"-fsanitize={os.environ['SANITIZE']}", "-g"] if os.environ.get("SANITIZE") else []

setup(
    name="mvgpt",
    packages=["mvgpt", "mvgpt.train", "mvgpt.evaluate", "mvgpt.serve"],
    package_dir={"mvgpt": "mvgpt", "mvgpt.train": "train", "mvgpt.evaluate": "evaluate", "mvgpt.serve": "serve"},
    package_data={"mvgpt": ["model_card.md"]},
    ext_modules=[Pybind11Extension("mvgpt.bpe", ["bpe/bpe.cpp"], cxx_std=17, extra_compile_args=["-O3"] + sanitize,
                                   extra_link_args=sanitize)],
    cmdclass={"build_ext": build_ext},
)
