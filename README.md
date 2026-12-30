# Optical design lab

[![tests](https://github.com/deeppunj/optical-design-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/deeppunj/optical-design-lab/actions/workflows/tests.yml)

A small lens design tool in Python that shows the physics behind each step. Personal project, simulation only.

![Focus position against wavelength for a single lens and a two-glass lens](demo_chromatic.png)

Glass bends blue light more than red, so a single lens focuses each colour at a different distance. In the example above the focus of a single N-BK7 lens moves by **2.3 mm** between 450 and 700 nm. Adding a second glass, N-F2, reduces this to **0.2 mm**.

## What it does

| Step | Module |
|---|---|
| Rays, lenses and free space as 2 x 2 matrices; focal length and image position | `ray.py`, `elements.py`, `system.py`, `analysis.py` |
| Beam expanders (Kepler and Galilean) | `builders.py` |
| Aperture stop, marginal ray and chief ray | `stops.py` |
| Refractive index of real glasses from the Sellmeier equation | `glass.py` |
| Thick lenses and achromatic doublets | `lenses.py`, `solver.py` |
| Exact 3D ray tracing with Snell's law, spot diagrams | `raytrace.py` |
| Optimiser: changes radii and thicknesses to shrink the spot, and keeps the glass thick enough to be made | `optimizer.py` |
| Desktop window to edit a lens and see the result | `ui/app.py` |

Each module starts with a short lesson that explains the theory it uses.

## Run it

```
conda env create -f environment.yml
conda activate opticslab
python examples/demo_chromatic.py    # the figure above
python ui/app.py                     # the lens designer
pytest                               # the tests
```

## How it is checked

The tests compare the calculations with textbook formulas (thick lens, beam expander magnification), and the ray tracer with the open-source package [Optiland](https://github.com/HarrisonKramer/optiland). They run on GitHub Actions on every push.

## Limits

- Spherical surfaces only.
- The optimiser finds the nearest good design, so it needs a sensible starting point.
- It is a learning tool and does not replace commercial lens design software.
