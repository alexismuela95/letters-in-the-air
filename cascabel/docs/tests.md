# Tests of Cascabel

The verifier can also have errors. The first version accepted 26 of 77 programs that contain an error. One of them used the same name twice, and Cascabel confused the two variables. Others compared numbers with and without sign, which C converts in its own way. The causes were corrected, and the 77 programs are part of the tests.

Two more checks compare Cascabel with other tools:

- **Random programs.** A script writes programs, runs their C code and compares the result with the answer of Cascabel. In the last 420 programs, Cascabel accepted 163, and all of them gave the same result as C.
- **CBMC,** another verifier, reads the generated C of four programs and finds no error.

```bash
pip install -e ".[test]"
python -m pytest
python tests/random_programs.py 150    # needs a C compiler
```
