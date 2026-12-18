import os
import struct
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from tilelang_debugger.runtime import musa
from tilelang_debugger.runtime.backend import select_backend

from tilelang_debugger.runtime.musa_packets import DevicePackets


class BackendTests(unittest.TestCase):
    def test_runtime_selection(self):
        for requested, cuda, musa_present, expected in [
                ('auto', True, False, 'cuda'), ('auto', False, True, 'musa'),
                ('auto', True, True, 'musa'), ('cuda', True, True, 'cuda'),
                ('musa', True, True, 'musa'), ('cuda', False, True, None),
                ('musa', True, False, None), ('auto', False, False, None)]:
            with self.subTest(requested=requested, cuda=cuda, musa=musa_present):
                torch = SimpleNamespace(version=SimpleNamespace(cuda='12' if cuda else None),
                                        cuda=SimpleNamespace(is_available=lambda: cuda))
                if musa_present:
                    torch.musa = SimpleNamespace(is_available=lambda: True)
                with patch.dict(os.environ, TLDBG_BACKEND=requested), patch.object(musa, 'available', return_value=musa_present):
                    if expected:
                        self.assertEqual(select_backend(torch=torch), expected)
                    else:
                        with self.assertRaises(RuntimeError):
                            select_backend(torch=torch)

    def test_driver_and_capture_agree(self):
        with patch.dict(os.environ, TLDBG_BACKEND='musa'):
            with self.assertRaisesRegex(ValueError, 'driver requested cuda'):
                select_backend('cuda')
        with patch.dict(os.environ, TLDBG_BACKEND='invalid'):
            with self.assertRaisesRegex(ValueError, 'TLDBG_BACKEND'):
                select_backend()


class MusaVersionTests(unittest.TestCase):
    def test_wrong_version_rejected_before_gpu_setup(self):
        with self.assertRaisesRegex(RuntimeError, "MUSA capture requires"):
            musa.environment(None, SimpleNamespace(__version__="0.1.8+musa.3"))


class MusaBufferTests(unittest.TestCase):
    def setUp(self):
        self.transport = DevicePackets(1, 12, [('v', 'D', 10)])

    def test_single_record_preserves_unsigned_words(self):
        raw = struct.pack('<14I', 1, 0, 1, 0, 0, 0, 3, 0, 0, 1, 1 << 21, 0, 0xffffffff, 0)
        self.assertEqual(list(self.transport.lines(raw)),
                         ['TLDBG3|v|D|0|0|0|3|0|0|9007199254740993|0|4294967295|0|Z'])

    def test_overflow_and_sticky_flag(self):
        for count, flag in [(2, 0), (0, 1)]:
            with self.assertRaisesRegex(ValueError, 'overflow'):
                list(self.transport.lines(struct.pack('<II', count, flag)))

    def test_invalid_rows_rejected(self):
        for raw in (b'', struct.pack('<II',1,0), struct.pack('<14I',1,0,*([0]*12))):
            with self.assertRaises(ValueError):
                list(self.transport.lines(raw))
