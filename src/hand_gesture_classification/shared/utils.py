import functools
from time import perf_counter


def measure_time(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = perf_counter()  
        result = func(*args, **kwargs)
        time = perf_counter() - start
        return result, time
    return wrapper
