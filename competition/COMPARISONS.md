# Repeated measurements

Check out `98b322020bbf8a67eed4c06327b535851ed3ca94`. Use `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Each comparison uses three repeats per revision.

```sh
python3 scripts/benchmarks/reference/compare.py run qwen3.5-35b-a3b-sft-ep8 --base 12fac07e14228bdd873c2dd06283f4f0325bb36f --repeats 3 --points all --out "../results/qwen3.5-35b-a3b-sft-ep8"
python3 scripts/benchmarks/reference/compare.py report "../results/qwen3.5-35b-a3b-sft-ep8"
```

```sh
python3 scripts/benchmarks/reference/compare.py run qwen3-4b-tokenization-cpu16 --base 12fac07e14228bdd873c2dd06283f4f0325bb36f --repeats 3 --points all --out "../results/qwen3-4b-tokenization-cpu16"
python3 scripts/benchmarks/reference/compare.py report "../results/qwen3-4b-tokenization-cpu16"
```

```sh
python3 scripts/benchmarks/reference/compare.py run qwen3-4b-data-processing-cpu16 --base 12fac07e14228bdd873c2dd06283f4f0325bb36f --repeats 3 --points all --out "../results/qwen3-4b-data-processing-cpu16"
python3 scripts/benchmarks/reference/compare.py report "../results/qwen3-4b-data-processing-cpu16"
```
