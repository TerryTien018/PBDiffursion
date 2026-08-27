"""Diagnostic analysis of the generation process itself, as opposed to its output.

`src/evaluation/` scores finished images. This package instruments the denoising
run — currently cross-attention — to ask which part of a prompt actually acted on
the image, a question no post-hoc image metric can answer.
"""
