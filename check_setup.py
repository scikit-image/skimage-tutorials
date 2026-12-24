"""Check if runtime dependencies are installed.

The script currently does not check for specified optional requirements, e.g.
'scikit-image[data]'.
"""

import sys
import os
from packaging.requirements import Requirement

if sys.version_info.major < 3:
    print('[!] You are running an old version of Python. '
          'This tutorial requires Python 3.')

    sys.exit(1)

with open(os.path.join(os.path.dirname(__file__), 'requirements.txt')) as f:
    reqs = f.readlines()

reqs = [Requirement(req.strip()) for req in reqs if req.strip()]

pkg_names = {
    'line-profiler': 'line_profiler',
    'pywavelets': 'pywt',
    'scikit-image': 'skimage',
    'scikit-learn': 'sklearn'
}

for req in reqs:
    pkg = req.name
    module_name = pkg_names.get(pkg, pkg)
    try:
        m = __import__(module_name)
        version_installed = m.__version__
        if req.specifier and not req.specifier.contains(
                version_installed, prereleases=True):
            status = 'X'
        else:
            status = 'OK'
    except ImportError as e:
        m = None
        if (pkg != 'numpy' and 'numpy' in str(e)):
            status = '?'
            version_installed = 'Needs NumPy'
        else:
            version_installed = 'Not installed'
            status = 'X'
    print(
        '[{}] {:<20} {}'.format(status, pkg.ljust(13), version_installed)
    )
