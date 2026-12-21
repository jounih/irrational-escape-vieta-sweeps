# Irrational escape and generic orbits of Vieta sweeps

Jouni Helminen · [Preprint](main.pdf) · [Source](main.tex)

Logarithmic escape along irrational directions bounds the dimension of orbit closures from below. We apply the criterion to rational recurrences and distinguish the quadratic case from higher powers.

## Reproduction

Run from this directory in a clean Python 3.12 environment with pdfLaTeX available.

```sh
python3 -m pip install sympy mpmath python-flint
python3 -B -W error verify.py
python3 -B -W error verify_rigidity.py
pdflatex main.tex
pdflatex main.tex
```

This unrefereed draft was developed with AI assistance in research, code
and writing. The finite checks cover examples and identities. They do
not constitute formal verification of the general mathematical arguments.

Manuscript [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · Code [MIT](LICENSE)
