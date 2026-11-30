# Scientific Toolkit

A Python toolkit for scientific computing and astrophysics. The project currently
provides validated vector operations built on NumPy, with additional scientific
dependencies available for future toolkit modules.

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

sum_vector = vector_add(a, b)             # [5.0, 7.0, 9.0]
difference = vector_subtract(a, b)        # [-3.0, -3.0, -3.0]
magnitude = vector_magnitude(a)           # sqrt(14)
unit_vector = vector_normalize(a)
dot = dot_product(a, b)                   # 32.0
cross = cross_product(a, b)               # [-3.0, 6.0, -3.0]
```

### Vector operations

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

Source code is under `src/scientific_toolkit`, and tests are under `tests`.
The dependency lockfile is `uv.lock`.