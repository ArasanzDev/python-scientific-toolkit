# Scientific Toolkit

A Python toolkit for scientific computing and astrophysics. The project currently
provides validated vector and matrix operations built on NumPy, with SciPy,
Astropy, and Matplotlib available for scientific workflows and future modules.

## Requirements

- Python 3.13 or newer
- [uv](https://docs.astral.sh/uv/) recommended for environment and dependency
  management

## Installation

Clone the repository and install the project with its development dependencies:

```bash
git clone https://github.com/ArasanzDev/python-scientific-toolkit.git
cd python-scientific-toolkit
uv sync --dev
```

To install only the runtime dependencies:

```bash
uv sync
```

## Usage

The vector API accepts Python sequences and NumPy arrays. Results are returned
as NumPy arrays for vector operations and as Python floats for scalar results.

```python
import numpy as np

from scientific_toolkit.vectors import (
    cross_product,
    dot_product,
    vector_add,
    vector_magnitude,
    vector_normalize,
    vector_subtract,
)

a = np.array([1.0, 2.0, 3.0])
b = np.array([4.0, 5.0, 6.0])

sum_vector = vector_add(a, b)  # [5.0, 7.0, 9.0]
difference = vector_subtract(a, b)  # [-3.0, -3.0, -3.0]
magnitude = vector_magnitude(a)  # sqrt(14)
unit_vector = vector_normalize(a)
dot = dot_product(a, b)  # 32.0
cross = cross_product(a, b)  # [-3.0, 6.0, -3.0]
```

### Vector API

| Function | Description |
| --- | --- |
| `vector_add(a, b)` | Element-wise addition |
| `vector_subtract(a, b)` | Element-wise subtraction |
| `vector_magnitude(a)` | Euclidean norm |
| `vector_normalize(a)` | Unit vector in the same direction |
| `dot_product(a, b)` | Scalar dot product |
| `cross_product(a, b)` | Cross product of two 3D vectors |

Inputs must be non-empty, one-dimensional numeric vectors. Binary operations
require matching shapes. `vector_normalize` rejects zero vectors, and
`cross_product` requires 3D vectors; invalid inputs raise `ValueError`.

### Matrix API

Matrix functions accept nested Python sequences and NumPy arrays. Matrix inputs
must be non-empty, two-dimensional, numeric, and finite.

```python
import numpy as np

from scientific_toolkit.matrices import (
    determinant,
    eigendecomposition,
    matrix_add,
    matrix_inverse,
    matrix_multiply,
    matrix_transpose,
)

A = np.array([[4.0, 7.0], [2.0, 6.0]])
B = np.array([[1.0, 2.0], [3.0, 4.0]])

sum_matrix = matrix_add(A, B)
product = matrix_multiply(A, B)
transpose = matrix_transpose(A)
det = determinant(A)                 # 10.0
inverse = matrix_inverse(A)
eigenvalues, eigenvectors = eigendecomposition(A)
```

| Function | Description |
| --- | --- |
| `matrix_add(A, B)` | Element-wise addition |
| `matrix_subtract(A, B)` | Element-wise subtraction |
| `matrix_multiply(A, B)` | Matrix product |
| `matrix_transpose(A)` | Matrix transpose |
| `determinant(A)` | Determinant of a square matrix |
| `matrix_inverse(A)` | Inverse of a nonsingular square matrix |
| `eigendecomposition(A)` | Eigenvalues and eigenvectors of a square matrix |

Binary addition and subtraction require matching shapes. Matrix multiplication
requires compatible dimensions. Determinants, inverses, and eigendecompositions
require square matrices; singular matrices cannot be inverted. Invalid inputs
raise `ValueError`.

## Development

Run the test suite:

```bash
uv run pytest
```

Run the test suite with coverage:

```bash
uv run pytest --cov=scientific_toolkit
```

Check formatting and lint rules:

```bash
uv run ruff check .
```

Run strict static type checking:

```bash
uv run mypy src
```

Start JupyterLab for interactive scientific work:

```bash
uv run jupyter lab
```

Source code is under `src/scientific_toolkit`, and tests are under `tests`.
The dependency lockfile is `uv.lock`. Runtime dependencies include NumPy, SciPy,
Astropy, and Matplotlib. Development dependencies also include pytest,
pytest-cov, Hypothesis, Ruff, mypy, JupyterLab, and ipykernel.