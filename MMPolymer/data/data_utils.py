# This source code is licensed under the GPL-3.0 license found in the
# LICENSE file in the root directory of this source tree.

import numpy as np
import contextlib


@contextlib.contextmanager
def numpy_seed(seed, *addl_seeds):
    """Context manager which seeds the NumPy PRNG with the specified seed and
    restores the state afterward"""
    if seed is None:
        yield
        return
    if len(addl_seeds) > 0:
        # Combine base seed with additional seeds (e.g., epoch, index) via hash
        # This creates unique, deterministic seeds for each (seed, epoch, index) tuple
        # Ensures: same molecule + same epoch = same conformer samples every time
        # Enables: different epochs sample different conformers for data augmentation
        seed = int(hash((seed, *addl_seeds)) % 1e6)
    # Save current numpy random state to restore after sampling
    state = np.random.get_state()
    # Set deterministic seed for reproducible conformer sampling
    np.random.seed(seed)
    try:
        yield
    finally:
        # Restore original random state to avoid affecting other random operations
        np.random.set_state(state)
