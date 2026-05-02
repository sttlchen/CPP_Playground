# Python vs C++ MCMC Benchmark

This benchmark compares a pure Python random-walk Metropolis sampler with a compiled C++ version of the same workload. Both use a symmetric uniform random-walk proposal, target a standard normal distribution, and report sampling time, draws per second, acceptance rate, posterior mean, and variance.

Run it with uv:

```powershell
uv run python benchmark.py --samples 1000000 --warmup 10000 --repeats 3 --rebuild
```

Run the C++ sampler directly:

```powershell
g++ -O3 -DNDEBUG -std=c++17 sim.cpp -o sim.exe
.\sim.exe --samples 1000000 --warmup 10000 --step 1.0 --seed 42
```

The Python and C++ samplers use different standard-library uniform generators, so exact chains are not expected to match. The benchmark compares equivalent work rather than identical random draws.
