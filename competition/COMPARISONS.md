# Repeated measurements

Check out `bf1530a4ed5a9d291da18b409d0858d0cda73506`. Use `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Each comparison uses three repeats per revision.

```sh
python3 scripts/benchmarks/reference/compare.py run gpt-oss-20b-sft-ep8 --base 12fac07e14228bdd873c2dd06283f4f0325bb36f --repeats 3 --points all --out "../results/gpt-oss-20b-sft-ep8"
python3 scripts/benchmarks/reference/compare.py report "../results/gpt-oss-20b-sft-ep8"
```

```sh
python3 scripts/benchmarks/reference/compare.py run gpt-oss-20b-tokenization-cpu16 --base 12fac07e14228bdd873c2dd06283f4f0325bb36f --repeats 3 --points all --out "../results/gpt-oss-20b-tokenization-cpu16"
python3 scripts/benchmarks/reference/compare.py report "../results/gpt-oss-20b-tokenization-cpu16"
```

```sh
python3 scripts/benchmarks/reference/compare.py run gpt-oss-20b-data-processing-cpu16 --base 12fac07e14228bdd873c2dd06283f4f0325bb36f --repeats 3 --points all --out "../results/gpt-oss-20b-data-processing-cpu16"
python3 scripts/benchmarks/reference/compare.py report "../results/gpt-oss-20b-data-processing-cpu16"
```
