"""Same canonical dataset read with different process counts and tile shapes."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import h5py
import numpy as np

executable = str(Path(sys.argv[1]).resolve())
launcher = str(Path(sys.argv[2]).resolve())
flag = sys.argv[3]
root = Path(sys.argv[4]).resolve()
root.mkdir(parents=True, exist_ok=True)
# Preserve CMake launcher flags, including node placement and CPU binding.
pre_marker = sys.argv.index('--pre', 5)
post_marker = sys.argv.index('--post', pre_marker + 1)
pre_flags = sys.argv[pre_marker + 1:post_marker]
post_flags = sys.argv[post_marker + 1:]
with tempfile.TemporaryDirectory(prefix='cross-ranks-', dir=root) as directory:
    path = Path(directory) / 'canonical.h5'
    for stage, ranks in [('write', 2), ('read', 3), ('read', 4)]:
        env = dict(os.environ, AUTOQC_STORAGE_CROSS_STAGE=stage,
                   AUTOQC_STORAGE_CROSS_PATH=str(path))
        subprocess.run([launcher, flag, str(ranks), *pre_flags, executable, *post_flags,
                        '--gtest_filter=StorageMpi.SharedFileDifferentRanksAndTiling'],
                       env=env, check=True, timeout=45)
    i, j = np.indices((7, 11))
    reference = ((3 * i + j) % 13) * 0.1 - 0.3 + 1j * ((i + j) % 7) * 0.03
    with h5py.File(path, 'r') as file:
        assert file.attrs['storage_scope'] == 2
        assert file.attrs['generation'] == 19
        assert file.attrs['state'] == 0
        np.testing.assert_array_equal(file['arrays/data/data'][:], reference)
    print(json.dumps({'write_ranks': 2, 'read_ranks': [3, 4],
                      'writer_tiles': [2, 3], 'reader_tiles': [3, 5],
                      'backend': 'RootStreaming', 'status': 'passed',
                      'parallel_hdf5_evidence': False}))
