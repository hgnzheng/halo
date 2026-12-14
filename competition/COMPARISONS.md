# Repeated measurements

Check out `5f562185e381405544ae8727fbeb4be17c72bdb9`. Use `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Each comparison uses three repeats per revision.

```sh
python3 scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu --base 12fac07e14228bdd873c2dd06283f4f0325bb36f --repeats 3 --points all --out "../results/inkling2-mini-sft-lora-1gpu"
python3 scripts/benchmarks/reference/compare.py report "../results/inkling2-mini-sft-lora-1gpu"
```

```sh
python3 scripts/benchmarks/reference/compare.py run inkling2-small-tokenization-cpu16 --base 12fac07e14228bdd873c2dd06283f4f0325bb36f --repeats 3 --points all --out "../results/inkling2-small-tokenization-cpu16"
python3 scripts/benchmarks/reference/compare.py report "../results/inkling2-small-tokenization-cpu16"
```

```sh
python3 scripts/benchmarks/reference/compare.py run inkling2-small-data-processing-cpu16 --base 12fac07e14228bdd873c2dd06283f4f0325bb36f --repeats 3 --points all --out "../results/inkling2-small-data-processing-cpu16"
python3 scripts/benchmarks/reference/compare.py report "../results/inkling2-small-data-processing-cpu16"
```
