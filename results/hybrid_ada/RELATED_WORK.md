# Closest related work

Sukhbaatar, Grave, Bojanowski and Joulin learn the span available to individual attention heads. Their work establishes adjustable span as a prior idea. This screen fixes every layer's window before compilation and learns only the existing soft2 compressor inside Mid. [Adaptive Attention Span in Transformers, ACL 2019](https://aclanthology.org/P19-1032/)

Poolingformer combines fine local attention with a wider pooled level. Its two sequential attention levels differ from Mid's single normalized distribution over local tokens and distant representatives. It establishes multiresolution local-plus-pooled attention as a close precedent. [Poolingformer, ICML 2021](https://proceedings.mlr.press/v139/zhang21h.html)

LongT5 constructs transient global representations from the input, allowing local encoder attention to access block-level context. Mid similarly makes summaries available to each query, using paired soft key/value centroids and multiplicity in the score. [LongT5, Findings of NAACL 2022](https://aclanthology.org/2022.findings-naacl.55/)

ModernBERT uses global attention every third layer and sliding-window attention in the remaining layers. A and D are mechanism controls for that scheduling principle with the widths, backbone and objective of this experiment. Neither the three-mode interface nor a periodic global layer establishes architectural novelty. [ModernBERT, §2.1.2](https://arxiv.org/html/2412.13663v2)
