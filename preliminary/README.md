# Preliminary single-vector comparison

This exploratory version predates the detailed three-vector protocol. It uses a different stopping rule and error metric. The main study is in the [repository root](../README.md).

From this directory, with the parent project's requirements installed, run

```sh
python -m unittest test_msvd -v
python msvd.py --trials 100 --jobs 4 --out replay
```

The separate Iris validation in this version uses the upstream README example and a 20-step limit. Its results are not directly comparable to Figure 3a. See [NOTICE.txt](NOTICE.txt) and the [upstream license](../LICENSE).
