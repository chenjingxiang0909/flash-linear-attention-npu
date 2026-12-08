"""Initialize ACL with the lite exception dump configuration before starting ATK."""
import argparse
import ctypes
import os
import re
from pathlib import Path
import runpy
import shutil
import sys
from tempfile import TemporaryDirectory


def verify_log(log_path, expected):
    """Verify the raw sanitizer result even when ATK reports success."""
    clean = 0
    active = None
    for number, line in enumerate(log_path.read_text().splitlines(), 1):
        start = re.search(r"Start memcheck sanitizer on kernel (MegaGdnPrefill_\S+)$", line)
        finish = re.search(r"Sanitizer finished on kernel (MegaGdnPrefill_\S+)\. (.*)$", line)
        if start:
            if active is not None:
                raise ValueError(f"{log_path}:{number} starts a kernel before {active} finishes")
            active = start.group(1)
        elif active is not None and re.match(r"^=+\s+(WARNING|ERROR):", line):
            raise ValueError(f"{log_path}:{number} reports a diagnostic for {active}: {line}")
        elif finish:
            if finish.group(1) != active or finish.group(2) != "No error detected.":
                raise ValueError(f"kernel memory check failed in {log_path}:{number}: {line}")
            active = None
            clean += 1
    if expected < 1 or active is not None or clean != expected:
        raise ValueError(f"expected {expected} complete kernel checks in {log_path}, found {clean}, pending {active}")
    print(f"{clean} MegaGdnPrefill kernel memory checks passed")


def main():
    atk = shutil.which("atk")
    if atk is None:
        raise RuntimeError("ATK executable was not found in the active environment")
    with TemporaryDirectory() as temp:
        config = Path(temp) / "acl.json"
        config.write_text('{"dump":{"dump_scene":"lite_exception"}}')
        acl = ctypes.CDLL("libascendcl.so", mode=ctypes.RTLD_GLOBAL)
        acl.aclInit.argtypes = [ctypes.c_char_p]
        acl.aclInit.restype = ctypes.c_int
        status = acl.aclInit(os.fsencode(config))
        if status:
            raise RuntimeError(f"aclInit(lite_exception) returned {status}")
        sys.argv[0] = atk
        runpy.run_path(atk, run_name="__main__")


if __name__ == "__main__":
    if sys.argv[1:2] == ["verify"]:
        parser = argparse.ArgumentParser(description=verify_log.__doc__)
        parser.add_argument("log", type=Path)
        parser.add_argument("--cases", type=int, required=True)
        options = parser.parse_args(sys.argv[2:])
        verify_log(options.log, options.cases)
    else:
        main()
