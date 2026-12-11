# Manuscript

`main.tex` is the anonymous manuscript in the [ICLR 2027 style](https://iclr.cc/Conferences/2027/AuthorGuidelines). The bibliography and all figure files are included. On Overleaf, upload the contents of this directory and select `main.tex` as the main document. To compile locally from this directory:

```sh
mkdir -p ../runs/manuscript
latexmk -pdf -outdir=../runs/manuscript main.tex
```

See the [experiment evidence](../docs/paper/README.md) for the archived data, configurations, and reproduction commands.
