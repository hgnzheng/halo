# Repeated measurements

Check out `f24d53741e29cc33fb1fde09037ddd89a6201ee6`. Use `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Each comparison uses three repeats per revision.

```sh
python3 scripts/benchmarks/reference/compare.py run nemotron-3.5-lightning-sft-ep8 --base 12fac07e14228bdd873c2dd06283f4f0325bb36f --repeats 3 --points all --out "../results/nemotron-3.5-lightning-sft-ep8"
python3 scripts/benchmarks/reference/compare.py report "../results/nemotron-3.5-lightning-sft-ep8"
```

```sh
python3 scripts/benchmarks/reference/compare.py run nemotron-3.5-lightning-tokenization-cpu16 --base 12fac07e14228bdd873c2dd06283f4f0325bb36f --repeats 3 --points all --out "../results/nemotron-3.5-lightning-tokenization-cpu16"
python3 scripts/benchmarks/reference/compare.py report "../results/nemotron-3.5-lightning-tokenization-cpu16"
```

```sh
python3 scripts/benchmarks/reference/compare.py run nemotron-3.5-lightning-data-processing-cpu16 --base 12fac07e14228bdd873c2dd06283f4f0325bb36f --repeats 3 --points all --out "../results/nemotron-3.5-lightning-data-processing-cpu16"
python3 scripts/benchmarks/reference/compare.py report "../results/nemotron-3.5-lightning-data-processing-cpu16"
```
