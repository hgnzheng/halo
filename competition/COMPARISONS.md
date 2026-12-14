# Repeated measurements

Check out `49bc07bd9dcd980b275af3660e81516ea14fef5b`. Use `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Each comparison uses three repeats per revision.

```sh
python3 scripts/benchmarks/reference/compare.py run muse-glimmer-30b-sft-tp2 --base 12fac07e14228bdd873c2dd06283f4f0325bb36f --repeats 3 --points all --out "../results/muse-glimmer-30b-sft-tp2"
python3 scripts/benchmarks/reference/compare.py report "../results/muse-glimmer-30b-sft-tp2"
```

```sh
python3 scripts/benchmarks/reference/compare.py run muse-glimmer-30b-tokenization-cpu16 --base 12fac07e14228bdd873c2dd06283f4f0325bb36f --repeats 3 --points all --out "../results/muse-glimmer-30b-tokenization-cpu16"
python3 scripts/benchmarks/reference/compare.py report "../results/muse-glimmer-30b-tokenization-cpu16"
```

```sh
python3 scripts/benchmarks/reference/compare.py run muse-glimmer-30b-data-processing-cpu16 --base 12fac07e14228bdd873c2dd06283f4f0325bb36f --repeats 3 --points all --out "../results/muse-glimmer-30b-data-processing-cpu16"
python3 scripts/benchmarks/reference/compare.py report "../results/muse-glimmer-30b-data-processing-cpu16"
```
