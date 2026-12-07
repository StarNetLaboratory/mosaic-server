import subprocess
import sys
import unittest


class ImportTests(unittest.TestCase):
    def test_metadata_import_is_light(self):
        code = "import sys; import mosaic_inference; assert 'torch' not in sys.modules; assert 'h5py' not in sys.modules; assert 'accelerate' not in sys.modules"
        subprocess.run([sys.executable, "-c", code], check=True)
