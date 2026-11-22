"""
Installs glove-python (from glove import Glove) on a recent Python under Linux (Kaggle, Colab, local).
In a notebook cell:  !python scripts/install_glove_python.py
(On Kaggle, enable "Internet" in the session settings. Requires git and a C/C++ compiler.)
"""
import subprocess
import sys
from pathlib import Path

SETUP_PY = '''
import numpy
from setuptools import setup, find_packages, Extension
from Cython.Build import cythonize

common = dict(include_dirs=[numpy.get_include()],
              extra_compile_args=["-fopenmp", "-O3", "-ffast-math"],
              extra_link_args=["-fopenmp"])
extensions = [
    Extension("glove.glove_cython", ["glove/glove_cython.pyx"], **common),
    Extension("glove.metrics.accuracy_cython", ["glove/metrics/accuracy_cython.pyx"], **common),
    Extension("glove.corpus_cython", ["glove/corpus_cython.pyx"],
              language="c++", libraries=["stdc++"], **common),
]
setup(name="glove_python", version="0.1.0", packages=find_packages(exclude=["tests"]),
      ext_modules=cythonize(extensions, language_level=3))
'''


def sh(*cmd, cwd=None):
    print("$", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=cwd)


src = Path("glove-python")
if not src.exists():
    sh("git", "clone", "--depth", "1", "https://github.com/maciejkula/glove-python.git", str(src))
sh(sys.executable, "-m", "pip", "install", "-q", "cython", "setuptools", "wheel")
(src / "setup.py").write_text(SETUP_PY)            # updated setup.py (recent Cython and setuptools)
sh(sys.executable, "-m", "pip", "install", "-q", ".", "--no-build-isolation", "--no-deps", cwd=str(src))

# Check (in a new process, outside the source folder)
test = ("from glove import Glove; import scipy.sparse as sp, numpy as np; "
        "X = sp.coo_matrix(np.array([[1., 2.], [0., 3.]])); m = Glove(no_components=4, random_state=0); "
        "m.fit(X, epochs=2, no_threads=1); print('glove-python installed:', m.word_vectors.shape)")
sh(sys.executable, "-c", test, cwd="/")