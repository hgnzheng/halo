# Repeated measurements

Check out `83f325014e168d4c178c6771be8a3218db36ceee`. Use `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Each comparison uses three repeats per revision.

```sh
python3 scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-sft-ep8 --base 12fac07e14228bdd873c2dd06283f4f0325bb36f --repeats 3 --points all --out "../results/gemma4-26b-a4b-sft-ep8"
python3 scripts/benchmarks/reference/compare.py report "../results/gemma4-26b-a4b-sft-ep8"
```

```sh
python3 scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-tokenization-cpu16 --base 12fac07e14228bdd873c2dd06283f4f0325bb36f --repeats 3 --points all --out "../results/gemma4-26b-a4b-tokenization-cpu16"
python3 scripts/benchmarks/reference/compare.py report "../results/gemma4-26b-a4b-tokenization-cpu16"
```

```sh
python3 scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-data-processing-cpu16 --base 12fac07e14228bdd873c2dd06283f4f0325bb36f --repeats 3 --points all --out "../results/gemma4-26b-a4b-data-processing-cpu16"
python3 scripts/benchmarks/reference/compare.py report "../results/gemma4-26b-a4b-data-processing-cpu16"
```
