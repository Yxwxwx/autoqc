"""Independent processes avoid mixing h5py's HDF5 with C++'s installed HDF5."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import h5py
import numpy as np

executable = str(Path(sys.argv[1]).resolve())
root = Path(sys.argv[2]).resolve()
root.mkdir(parents=True, exist_ok=True)

def invoke(stage, path):
    env = dict(os.environ, AUTOQC_STORAGE_INTEROP_STAGE=stage,
               AUTOQC_STORAGE_INTEROP_PATH=str(path))
    subprocess.run([executable, '--gtest_filter=Storage.H5pyInteroperability'],
                   env=env, check=True, timeout=30)

with tempfile.TemporaryDirectory(prefix='h5py-', dir=root) as directory:
    directory = Path(directory)
    cpp = directory / 'cpp.h5'
    invoke('write', cpp)
    values = np.arange(30).astype(np.float64)
    reference = ((values - 7) + 1j * (values % 5)).reshape(2, 3, 5).transpose(1, 2, 0).conj()
    integers = np.array([-(2**63), -(2**53)-1, 2**53+1, 2**63-1], dtype='<i8')
    with h5py.File(cpp, 'r') as file:
        assert file.attrs['schema_version'] == 1
        assert file.attrs['generation'] == 23
        assert file.attrs['state'] == 0
        data = file['arrays/complex/data']
        assert data.shape == (3, 5, 2) and data.chunks == (2, 3, 1)
        assert data.dtype == np.dtype('<c16')
        assert data.attrs['logical_dtype'] == b'complex128'
        assert data.attrs['logical_order'] == b'C'
        assert data.attrs['complex_encoding'] == b'compound_r_i'
        np.testing.assert_array_equal(data[:], reference)
        np.testing.assert_array_equal(file['arrays/integer/data'][:], integers)
    python = directory / 'python.h5'
    with h5py.File(python, 'x') as file:
        for key, value in [('schema_version', 1), ('generation', 31), ('state', 0)]:
            file.attrs.create(key, np.uint64(value), dtype='<u8')
        for name, data, dtype, encoding in [
            ('complex', reference, b'complex128', b'compound_r_i'),
            ('integer', integers, b'int64', b'none')]:
            dataset = file.create_dataset(f'arrays/{name}/data', data=data)
            dataset.attrs['logical_dtype'] = np.bytes_(dtype)
            dataset.attrs['logical_order'] = np.bytes_('C')
            dataset.attrs['complex_encoding'] = np.bytes_(encoding)
            dataset.attrs.create('generation', np.uint64(31), dtype='<u8')
    invoke('read', python)
    print(json.dumps({'h5py': h5py.__version__, 'python_hdf5': h5py.version.hdf5_version,
                      'numpy': np.__version__, 'directions': ['C++ -> h5py', 'h5py -> C++'],
                      'datasets_per_direction': 2, 'status': 'passed'}))
