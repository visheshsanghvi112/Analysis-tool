import time
from collections import OrderedDict
from functools import wraps
from threading import Lock
import copy


class TTLInMemoryCache:
    """
    A thread-safe bounded In-Memory Cache with TTL (Time To Live).
    Evicts expired entries and bounds total entries to prevent unbounded memory growth.
    """
    def __init__(self, maxsize: int = 1000):
        self._cache = OrderedDict()
        self._maxsize = max(1, maxsize)
        self._lock = Lock()

    def get(self, key):
        now = time.time()
        with self._lock:
            if key in self._cache:
                value, expires_at = self._cache[key]
                if now < expires_at:
                    self._cache.move_to_end(key)
                    # Return a deep copy to prevent mutation of cached data
                    return copy.deepcopy(value)
                del self._cache[key]
        return None

    def set(self, key, value, ttl_seconds):
        expires_at = time.time() + ttl_seconds
        with self._lock:
            now = time.time()
            # Purge expired entries if approaching capacity
            if len(self._cache) >= self._maxsize:
                expired_keys = [k for k, (_, exp) in self._cache.items() if now >= exp]
                for ek in expired_keys:
                    del self._cache[ek]
            while len(self._cache) >= self._maxsize:
                self._cache.popitem(last=False)
            # Store a deep copy of the value to prevent external mutations from affecting cache
            self._cache[key] = (copy.deepcopy(value), expires_at)
            self._cache.move_to_end(key)

    def clear(self):
        with self._lock:
            self._cache.clear()


# Global cache store instance
cache_store = TTLInMemoryCache(maxsize=1000)


def _freeze_key_part(val):
    try:
        hash(val)
        return val
    except TypeError:
        return repr(val)


def cache_ttl(seconds=300):
    """
    Decorator to cache a function's return value for a specified duration.
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            # Create a unique, hashable cache key based on function name and args/kwargs
            key = (
                func.__name__,
                tuple(_freeze_key_part(a) for a in args),
                tuple((k, _freeze_key_part(v)) for k, v in sorted(kwargs.items())),
            )
            cached_val = cache_store.get(key)
            if cached_val is not None:
                return cached_val

            result = func(*args, **kwargs)
            # Only cache non-empty/successful results
            if result is not None:
                cache_store.set(key, result, seconds)
            return result
        return wrapper
    return decorator
