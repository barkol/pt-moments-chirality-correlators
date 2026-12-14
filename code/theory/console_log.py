"""Copy everything a script prints to a log file as well (the archived *.log files are such copies)."""
import sys


class _Tee:
    def __init__(self, path):
        self.f = open(path, 'w')
        self.s = sys.stdout

    def write(self, x):
        self.s.write(x)
        self.f.write(x)
        self.f.flush()

    def flush(self):
        self.s.flush()
        self.f.flush()


def log_to(path):
    """From now on, print() writes to stdout and to `path`."""
    sys.stdout = _Tee(path)
    return path
