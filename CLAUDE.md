# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`py2c.py` is a single-file Python-to-C compiler using only the standard library. It translates a Python program into one self-contained C file, and can build that into a native executable. This directory is its own git repo, separate from the home-directory repo above it.

## Commands

```
python py2c.py prog.py                  # write prog.c
python py2c.py prog.py -o out.c         # choose the C file name
python py2c.py prog.py --build          # write prog.c and build prog.exe
python py2c.py prog.py --run [args]     # build in a temp dir and run; writes nothing here
```

- `--build` and `--run` need gcc or clang. The compiler is `$CC` if set, otherwise the first of gcc, cc, clang on PATH. Here that is MSYS2 gcc (`C:/msys64/ucrt64/bin`).
- `--build -o NAME` names the executable only. The `.c` file is still written next to the source, overwriting any existing one.
- `--run` takes everything after it as program arguments, so put it last.

## Checking a change

There is no test suite. Compare the compiled program's output with CPython's: run `python prog.py` and `python py2c.py prog.py --run`, and diff the two. `example.py` covers the widest range of features; `my_primes.py` is a small case.

## Generated files

`example.c`, `example.exe`, `my_primes.c` and `my_primes.exe` are generated but committed. Don't edit them by hand. They go stale when the `.py` source or `py2c.py` changes; regenerate with `--build`.

## Architecture of `py2c.py`

1. Python's `ast` module parses the source.
2. `Desugar` rewrites complex constructs (with, lambda, comprehensions) into simpler ones.
3. `Scope` and `Analyse` class each name as local, closure cell, global or built-in.
4. `Compiler` walks the tree and emits C.
5. `RUNTIME`, a large C source string that makes up roughly the second half of the file, is put in front of the generated code. It implements values, containers, exceptions and built-in methods. Runtime changes are made in that string, not in the generated `.c` files.

## Limits of the supported language

- Integers are 64-bit, not arbitrary precision.
- Only `math`, `sys` and `time` can be imported, each with limited contents. `typing` and `__future__` imports are ignored.
- Async code is not supported.
- Unsupported constructs should raise `CompileError` with the source node, so the user gets a line number.

## Other files

`compiler.py` and `compiler_p2c_windows.py` are empty.
