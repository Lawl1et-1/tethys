# Stored results

Written by `scripts/summarise.py`. Feature error is in units of the spread between species: lower is better.

## Embedding model: ast

### Feature error

|  | All whales and dolphins | Toothed whales | Toothed whales, shared band below 9 kHz | Toothed whales, tonal calls |
| --- | --- | --- | --- | --- |
| brownian | 0.58 | 0.86 | 0.89 | 0.82 |
| equipment | 0.61 | 0.83 | 0.84 | 0.77 |
| global | 0.84 | 0.87 | 0.85 | 0.83 |
| nearest | 0.58 | 0.93 | 0.89 | 0.83 |
| ou | 0.60 | 0.85 | 0.88 | 0.82 |
| pagel | 0.59 | 0.84 | 0.87 | 0.83 |
| weighted | 0.66 | 0.85 | 0.85 | 0.81 |

### Embedding similarity

|  | All whales and dolphins | Toothed whales | Toothed whales, shared band below 9 kHz | Toothed whales, tonal calls |
| --- | --- | --- | --- | --- |
| brownian | 0.34 | 0.07 | 0.07 | 0.13 |
| equipment | 0.45 | 0.13 | 0.13 | 0.13 |
| nearest | 0.34 | 0.11 | 0.11 | 0.13 |
| ou | 0.30 | 0.07 | 0.06 | 0.04 |
| pagel | 0.37 | 0.05 | 0.04 | 0.11 |
| weighted | 0.40 | 0.05 | 0.05 | 0.14 |

### 80% interval coverage

|  | All whales and dolphins | Toothed whales | Toothed whales, shared band below 9 kHz | Toothed whales, tonal calls |
| --- | --- | --- | --- | --- |
| brownian | 0.79 | 0.77 | 0.77 | 0.80 |
| ou | 0.80 | 0.78 | 0.77 | 0.80 |
| pagel | 0.78 | 0.78 | 0.77 | 0.79 |

### Whole group hidden

|  | Feature error | Embedding similarity |
| --- | --- | --- |
| brownian | 0.45 | 0.32 |
| equipment | 0.46 | 0.52 |
| global | 0.67 | n/a |
| nearest | 0.61 | 0.29 |
| ou | 0.46 | 0.23 |
| pagel | 0.41 | 0.40 |
| weighted | 0.51 | 0.44 |

### Species predicted from half of its own tapes

|  | Feature error | Embedding similarity |
| --- | --- | --- |
| mean | 0.49 | 0.57 |

### Shuffled tree

- all (28 species, 500 shuffles): feature error 0.587 against 0.841 (p = 0.002); embedding similarity 0.372 against 0.003 (p = 0.002)

- toothed (21 species, 500 shuffles): feature error 0.835 against 0.873 (p = 0.034); embedding similarity 0.043 against 0.003 (p = 0.146)

## Embedding model: beats_bio

### Feature error

|  | All whales and dolphins | Toothed whales | Toothed whales, shared band below 9 kHz | Toothed whales, tonal calls |
| --- | --- | --- | --- | --- |
| brownian | 0.58 | 0.86 | 0.89 | 0.82 |
| equipment | 0.61 | 0.83 | 0.84 | 0.77 |
| global | 0.84 | 0.87 | 0.85 | 0.83 |
| nearest | 0.58 | 0.93 | 0.89 | 0.83 |
| ou | 0.60 | 0.85 | 0.88 | 0.82 |
| pagel | 0.59 | 0.84 | 0.87 | 0.83 |
| weighted | 0.66 | 0.85 | 0.85 | 0.81 |

### Embedding similarity

|  | All whales and dolphins | Toothed whales | Toothed whales, shared band below 9 kHz | Toothed whales, tonal calls |
| --- | --- | --- | --- | --- |
| brownian | 0.47 | 0.16 | 0.16 | 0.22 |
| equipment | 0.57 | 0.10 | 0.10 | 0.14 |
| nearest | 0.46 | 0.17 | 0.17 | 0.24 |
| ou | 0.43 | 0.13 | 0.13 | 0.15 |
| pagel | 0.49 | 0.12 | 0.12 | 0.19 |
| weighted | 0.54 | 0.09 | 0.09 | 0.23 |

### 80% interval coverage

|  | All whales and dolphins | Toothed whales | Toothed whales, shared band below 9 kHz | Toothed whales, tonal calls |
| --- | --- | --- | --- | --- |
| brownian | 0.79 | 0.77 | 0.77 | 0.80 |
| ou | 0.80 | 0.78 | 0.77 | 0.80 |
| pagel | 0.78 | 0.78 | 0.77 | 0.79 |

### Whole group hidden

|  | Feature error | Embedding similarity |
| --- | --- | --- |
| brownian | 0.45 | 0.48 |
| equipment | 0.46 | 0.63 |
| global | 0.67 | n/a |
| nearest | 0.61 | 0.41 |
| ou | 0.46 | 0.37 |
| pagel | 0.41 | 0.54 |
| weighted | 0.51 | 0.57 |

### Species predicted from half of its own tapes

|  | Feature error | Embedding similarity |
| --- | --- | --- |
| mean | 0.49 | 0.64 |

### Shuffled tree

- all (28 species, 500 shuffles): feature error 0.587 against 0.841 (p = 0.002); embedding similarity 0.484 against 0.006 (p = 0.002)

- toothed (21 species, 500 shuffles): feature error 0.835 against 0.873 (p = 0.034); embedding similarity 0.114 against 0.005 (p = 0.038)

## Embedding model: clap

### Feature error

|  | All whales and dolphins | Toothed whales | Toothed whales, shared band below 9 kHz | Toothed whales, tonal calls |
| --- | --- | --- | --- | --- |
| brownian | 0.58 | 0.86 | 0.89 | 0.82 |
| equipment | 0.61 | 0.83 | 0.84 | 0.77 |
| global | 0.84 | 0.87 | 0.85 | 0.83 |
| nearest | 0.58 | 0.93 | 0.89 | 0.83 |
| ou | 0.60 | 0.85 | 0.88 | 0.82 |
| pagel | 0.59 | 0.84 | 0.87 | 0.83 |
| weighted | 0.66 | 0.85 | 0.85 | 0.81 |

### Embedding similarity

|  | All whales and dolphins | Toothed whales | Toothed whales, shared band below 9 kHz | Toothed whales, tonal calls |
| --- | --- | --- | --- | --- |
| brownian | 0.43 | 0.13 | 0.13 | 0.19 |
| equipment | 0.56 | 0.23 | 0.23 | 0.22 |
| nearest | 0.40 | 0.11 | 0.11 | 0.15 |
| ou | 0.42 | 0.06 | 0.05 | 0.05 |
| pagel | 0.46 | 0.15 | 0.14 | 0.20 |
| weighted | 0.48 | 0.10 | 0.10 | 0.19 |

### 80% interval coverage

|  | All whales and dolphins | Toothed whales | Toothed whales, shared band below 9 kHz | Toothed whales, tonal calls |
| --- | --- | --- | --- | --- |
| brownian | 0.79 | 0.77 | 0.77 | 0.80 |
| ou | 0.80 | 0.78 | 0.77 | 0.80 |
| pagel | 0.78 | 0.78 | 0.77 | 0.79 |

### Whole group hidden

|  | Feature error | Embedding similarity |
| --- | --- | --- |
| brownian | 0.45 | 0.41 |
| equipment | 0.46 | 0.60 |
| global | 0.67 | n/a |
| nearest | 0.61 | 0.37 |
| ou | 0.46 | 0.39 |
| pagel | 0.41 | 0.48 |
| weighted | 0.51 | 0.50 |

### Species predicted from half of its own tapes

|  | Feature error | Embedding similarity |
| --- | --- | --- |
| mean | 0.49 | 0.63 |

### Shuffled tree

- all (28 species, 500 shuffles): feature error 0.587 against 0.841 (p = 0.002); embedding similarity 0.461 against 0.008 (p = 0.002)

- toothed (21 species, 500 shuffles): feature error 0.835 against 0.873 (p = 0.034); embedding similarity 0.145 against 0.004 (p = 0.032)
