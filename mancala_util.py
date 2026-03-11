
from typing import Iterable
from functools import cache
import numpy as np



@cache # Cache the calculations from the 64 unique inputs.
def int_to_bit_array(n: int) -> list[int]:
    '''
    Convert an integer between 0 and 63 (inclusive) to an array representing its little-endian binary digit expansion.
    '''
    b = 1
    arr = [0] * 6
    for i in range(6):
        arr[i] = (b & n) >> i
        b <<= 1
    return arr

def ints_to_bit_arrays(n: Iterable[int]) -> np.ndarray:
    '''
    Convert integers between 0 and 63 (inclusive) to arrays representing their little-endian binary digit expansions.
    '''
    return np.array(tuple(map(int_to_bit_array, n)), dtype=int)



if __name__ == '__main__':
    from time import perf_counter_ns

    X = list(range(64))

    # Pre-compute all possible conversions, and display what they are.
    print('Pre-computing conversions...')

    start = perf_counter_ns()
    result = ints_to_bit_arrays(X)
    end = perf_counter_ns()

    print(f'Binary digit expansions of integers from 0 to 63:\n{result}\n')
    print(f'Total time: {(end - start) * 1e-6} ms')

    ITERATIONS = 100000
    print(f'Calling the function {ITERATIONS} times...')
    
    start = perf_counter_ns()
    for _ in range(ITERATIONS):
        ints_to_bit_arrays(X)
    end = perf_counter_ns()

    print(f'Mean ms per call: {(end - start) / (1e6 * ITERATIONS)}')
    
    # NOTE: Caching led to a 2.6x improvement in speed on my system.
