import numpy as np
import ctypes
import torch
import os
import sys
import glob
from torch.utils.data import Dataset

configured_dll = os.environ.get('NNUE_TRAINING_DATA_LOADER')
local_dllpath = ([configured_dll] if configured_dll else []) + [
    n for n in glob.glob('./*training_data_loader.*')
    if n.endswith('.so') or n.endswith('.dll') or n.endswith('.dylib')
]
local_dllpath = [n for n in local_dllpath if n and os.path.isfile(n)]
if not local_dllpath:
    raise RuntimeError(
        'Cannot find the training-data loader shared library. Set '
        'NNUE_TRAINING_DATA_LOADER to an explicit qualified build.'
    )
dllpath = os.path.abspath(local_dllpath[0])
_dll_directory_handles = []
if os.name == 'nt' and hasattr(os, 'add_dll_directory'):
    _dll_candidates = [os.path.dirname(dllpath)] + os.environ.get('PATH', '').split(os.pathsep)
    _dll_seen = set()
    for _dll_directory in _dll_candidates:
        if not _dll_directory:
            continue
        _dll_resolved = os.path.abspath(_dll_directory)
        if _dll_resolved.lower() in _dll_seen or not os.path.isdir(_dll_resolved):
            continue
        _dll_seen.add(_dll_resolved.lower())
        if (_dll_resolved == os.path.dirname(dllpath)
                or os.path.isfile(os.path.join(_dll_resolved, 'libwinpthread-1.dll'))):
            _dll_directory_handles.append(os.add_dll_directory(_dll_resolved))
dll = ctypes.cdll.LoadLibrary(dllpath)

class SparseBatch(ctypes.Structure):
    _fields_ = [
        ('num_inputs', ctypes.c_int),
        ('size', ctypes.c_int),
        ('is_white', ctypes.POINTER(ctypes.c_float)),
        ('outcome', ctypes.POINTER(ctypes.c_float)),
        ('score', ctypes.POINTER(ctypes.c_float)),
        ('num_active_white_features', ctypes.c_int),
        ('num_active_black_features', ctypes.c_int),
        ('max_active_features', ctypes.c_int),
        ('white', ctypes.POINTER(ctypes.c_int)),
        ('black', ctypes.POINTER(ctypes.c_int)),
        ('white_values', ctypes.POINTER(ctypes.c_float)),
        ('black_values', ctypes.POINTER(ctypes.c_float)),
        ('psqt_indices', ctypes.POINTER(ctypes.c_int)),
        ('layer_stack_indices', ctypes.POINTER(ctypes.c_int)),
    ]

    def get_tensors(self, device):
        white_values = torch.from_numpy(np.ctypeslib.as_array(self.white_values, shape=(self.size, self.max_active_features))).pin_memory().to(device=device, non_blocking=True)
        black_values = torch.from_numpy(np.ctypeslib.as_array(self.black_values, shape=(self.size, self.max_active_features))).pin_memory().to(device=device, non_blocking=True)
        white_indices = torch.from_numpy(np.ctypeslib.as_array(self.white, shape=(self.size, self.max_active_features))).pin_memory().to(device=device, non_blocking=True)
        black_indices = torch.from_numpy(np.ctypeslib.as_array(self.black, shape=(self.size, self.max_active_features))).pin_memory().to(device=device, non_blocking=True)
        us = torch.from_numpy(np.ctypeslib.as_array(self.is_white, shape=(self.size, 1))).pin_memory().to(device=device, non_blocking=True)
        them = 1.0 - us
        outcome = torch.from_numpy(np.ctypeslib.as_array(self.outcome, shape=(self.size, 1))).pin_memory().to(device=device, non_blocking=True)
        score = torch.from_numpy(np.ctypeslib.as_array(self.score, shape=(self.size, 1))).pin_memory().to(device=device, non_blocking=True)
        psqt_indices = torch.from_numpy(np.ctypeslib.as_array(self.psqt_indices, shape=(self.size,))).long().pin_memory().to(device=device, non_blocking=True)
        layer_stack_indices = torch.from_numpy(np.ctypeslib.as_array(self.layer_stack_indices, shape=(self.size,))).long().pin_memory().to(device=device, non_blocking=True)
        return us, them, white_indices, white_values, black_indices, black_values, outcome, score, psqt_indices, layer_stack_indices

SparseBatchPtr = ctypes.POINTER(SparseBatch)
ALICE_V2_FEATURE_SET = 'AliceHalfKAv2_hm_Rel-v1'


class TrainingDataProvider:
    def __init__(
        self,
        feature_set,
        create_stream,
        destroy_stream,
        fetch_next,
        destroy_part,
        filename,
        cyclic,
        num_workers,
        batch_size=None,
        filtered=False,
        random_fen_skipping=0,
        device='cpu'):

        self.feature_set = feature_set.encode('utf-8')
        self.create_stream = create_stream
        self.destroy_stream = destroy_stream
        self.fetch_next = fetch_next
        self.destroy_part = destroy_part
        self.filename = filename.encode('utf-8')
        self.cyclic = cyclic
        self.num_workers = num_workers
        self.batch_size = batch_size
        self.filtered = filtered
        self.random_fen_skipping = random_fen_skipping
        self.device = device

        self.stream = self.create_stream(
            self.feature_set,
            self.num_workers,
            self.filename,
            self.batch_size,
            cyclic,
            filtered,
            random_fen_skipping
        )
        if not self.stream:
            raise RuntimeError(
                f'Unable to create training-data stream for {feature_set!r} '
                f'from {filename!r}'
            )

    def __iter__(self):
        return self

    def __next__(self):
        v = self.fetch_next(self.stream)

        if v:
            tensors = v.contents.get_tensors(self.device)
            self.destroy_part(v)
            return tensors
        else:
            raise StopIteration

    def __del__(self):
        if hasattr(self, "stream"):
            self.destroy_stream(self.stream)

create_sparse_batch_stream = dll.create_sparse_batch_stream
create_sparse_batch_stream.restype = ctypes.c_void_p
create_sparse_batch_stream.argtypes = [
    ctypes.c_char_p,  # feature_set
    ctypes.c_int,     # num_workers
    ctypes.c_char_p,  # filename
    ctypes.c_int,     # batch_size
    ctypes.c_bool,    # cyclic
    ctypes.c_bool,    # filtered
    ctypes.c_int      # random_fen_skipping
]
destroy_sparse_batch_stream = dll.destroy_sparse_batch_stream
destroy_sparse_batch_stream.argtypes = [ctypes.c_void_p]

fetch_next_sparse_batch = dll.fetch_next_sparse_batch
fetch_next_sparse_batch.restype = SparseBatchPtr
fetch_next_sparse_batch.argtypes = [ctypes.c_void_p]
destroy_sparse_batch = dll.destroy_sparse_batch

try:
    create_alice_v2_sparse_batch_stream = dll.create_alice_v2_sparse_batch_stream
    create_alice_v2_sparse_batch_stream.restype = ctypes.c_void_p
    create_alice_v2_sparse_batch_stream.argtypes = create_sparse_batch_stream.argtypes

    destroy_alice_v2_sparse_batch_stream = dll.destroy_alice_v2_sparse_batch_stream
    destroy_alice_v2_sparse_batch_stream.argtypes = [ctypes.c_void_p]

    fetch_next_alice_v2_sparse_batch = dll.fetch_next_alice_v2_sparse_batch
    fetch_next_alice_v2_sparse_batch.restype = SparseBatchPtr
    fetch_next_alice_v2_sparse_batch.argtypes = [ctypes.c_void_p]

    destroy_alice_v2_sparse_batch = dll.destroy_alice_v2_sparse_batch
    destroy_alice_v2_sparse_batch.argtypes = [SparseBatchPtr]
except AttributeError:
    create_alice_v2_sparse_batch_stream = None


class SparseBatchProvider(TrainingDataProvider):
    def __init__(self, feature_set, filename, batch_size, cyclic=True, num_workers=1, filtered=False, random_fen_skipping=0, device='cpu'):
        super(SparseBatchProvider, self).__init__(
            feature_set,
            create_sparse_batch_stream,
            destroy_sparse_batch_stream,
            fetch_next_sparse_batch,
            destroy_sparse_batch,
            filename,
            cyclic,
            num_workers,
            batch_size,
            filtered,
            random_fen_skipping,
            device)


class AliceV2SparseBatchProvider(TrainingDataProvider):
    def __init__(self, feature_set, filename, batch_size, cyclic=True, num_workers=1, filtered=False, random_fen_skipping=0, device='cpu'):
        if create_alice_v2_sparse_batch_stream is None:
            raise RuntimeError(
                'The loaded training_data_loader does not expose the Alice v2 ABI'
            )
        super(AliceV2SparseBatchProvider, self).__init__(
            feature_set,
            create_alice_v2_sparse_batch_stream,
            destroy_alice_v2_sparse_batch_stream,
            fetch_next_alice_v2_sparse_batch,
            destroy_alice_v2_sparse_batch,
            filename,
            cyclic,
            num_workers,
            batch_size,
            filtered,
            random_fen_skipping,
            device)

class SparseBatchDataset(torch.utils.data.IterableDataset):
  def __init__(self, feature_set, filename, batch_size, cyclic=True, num_workers=1, filtered=False, random_fen_skipping=0, device='cpu'):
    super(SparseBatchDataset).__init__()
    self.feature_set = feature_set
    self.filename = filename
    self.batch_size = batch_size
    self.cyclic = cyclic
    self.num_workers = num_workers
    self.filtered = filtered
    self.random_fen_skipping = random_fen_skipping
    self.device = device

  def __iter__(self):
    provider_cls = AliceV2SparseBatchProvider if self.feature_set == ALICE_V2_FEATURE_SET else SparseBatchProvider
    return provider_cls(self.feature_set, self.filename, self.batch_size, cyclic=self.cyclic, num_workers=self.num_workers, filtered=self.filtered, random_fen_skipping=self.random_fen_skipping, device=self.device)

class FixedNumBatchesDataset(Dataset):
  def __init__(self, dataset, num_batches):
    super(FixedNumBatchesDataset, self).__init__()
    self.dataset = dataset
    self.iter = iter(self.dataset)
    self.num_batches = num_batches

  def __len__(self):
    return self.num_batches

  def __getitem__(self, idx):
    return next(self.iter)
