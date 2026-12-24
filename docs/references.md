# Architecture references

This map connects each architecture decision to supporting literature. The
papers justify the design requirements and component choices; LanceDB,
llama.cpp, and the Qwen models are engineering selections that satisfy those
requirements.

| Decision | Rationale | References |
| --- | --- | --- |
| Overall RAG architecture | Retrieval augments parametric generation for knowledge-intensive tasks; failures are stage-specific (retrieval, context, generation) | Lewis et al. [1]; Gao et al. [2]; Barnett et al. [3] |
| Dense bi-encoder retrieval | Captures semantic matches without keyword overlap; sentence embeddings make dense retrieval efficient | Karpukhin et al. [4]; Reimers & Gurevych [5]; Zhang et al. [10] |
| BM25 lexical branch | Exact game terms, acronyms, and version numbers are complementary to dense semantics | Robertson & Zaragoza [6]; Bruch et al. [8] |
| Hybrid fusion with RRF | Training-free rank fusion with no score calibration; RRF `k=60` is the standard baseline | Cormack et al. [7]; Bruch et al. [8] |
| Cross-encoder reranking | Retrieve-then-rerank applies a stronger model to a small candidate pool | Nogueira & Cho [9]; Zhang et al. [10] |
| Native metadata filtering / hybrid queries | Filtered search over vectors plus structured attributes is a core retrieval-engine requirement | Pan et al. [11]; Gollapudi et al. [12]; Patel et al. [13] |
| LanceDB embedded store | Embedded vector + BM25 + scalar-filter engine with a columnar random-access format; avoids a separate service | Pace et al. [14]; Rashmiks & Madushanka [15] |
| Section-aware chunking | Retrieval granularity affects performance; semantic chunking cost is not consistently justified | Chen et al. [16]; Qu et al. [17] |
| Focused context budget | Long-context models use context positions unevenly, so reranking and a bounded context matter | Liu et al. [18] |
| Citation validation | Attribution and citation quality should be evaluated separately from answer fluency | Gao et al. [19]; Bohnet et al. [20]; Asai et al. [21] |
| False-premise handling / abstention | QA systems must detect unanswerable questions and false presuppositions | Rajpurkar et al. [22]; Yu et al. [23]; Asai et al. [21] |
| Domain-specific diagnostic evaluation | No single retriever dominates across domains; evaluate retrieval stages on the target corpus | Thakur et al. [24]; Barnett et al. [3] |
| Ragas + LLM judge | Provides faithfulness and context/answer metrics; LLM judges have known biases | Es et al. [25]; Zheng et al. [26] |
| Local 4-bit generation | Weight-only quantization enables LLM deployment under GPU memory limits | Zhu et al. [27]; Frantar et al. [28]; Zhang et al. [10] |

## References

1. Lewis, P., Perez, E., Piktus, A., et al. (2020). **Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.** NeurIPS 2020. [arXiv:2005.11401](https://arxiv.org/abs/2005.11401)
2. Gao, Y., Xiong, Y., Gao, X., et al. (2023). **Retrieval-Augmented Generation for Large Language Models: A Survey.** [arXiv:2312.10997](https://arxiv.org/abs/2312.10997)
3. Barnett, S., Kurniawan, S., Thudumu, S., Brannelly, Z., & Abdelrazek, M. (2024). **Seven Failure Points When Engineering a Retrieval Augmented Generation System.** CAIN 2024. [arXiv:2401.05856](https://arxiv.org/abs/2401.05856) · [DOI:10.1145/3644815.3644945](https://doi.org/10.1145/3644815.3644945)
4. Karpukhin, V., Oğuz, B., Min, S., et al. (2020). **Dense Passage Retrieval for Open-Domain Question Answering.** EMNLP 2020. [arXiv:2004.04906](https://arxiv.org/abs/2004.04906)
5. Reimers, N., & Gurevych, I. (2019). **Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.** EMNLP-IJCNLP 2019. [arXiv:1908.10084](https://arxiv.org/abs/1908.10084)
6. Robertson, S., & Zaragoza, H. (2009). **The Probabilistic Relevance Framework: BM25 and Beyond.** Foundations and Trends in Information Retrieval, 3(4), 333–389. [DOI:10.1561/1500000019](https://doi.org/10.1561/1500000019)
7. Cormack, G. V., Clarke, C. L. A., & Büttcher, S. (2009). **Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods.** SIGIR 2009. [DOI:10.1145/1571941.1572114](https://doi.org/10.1145/1571941.1572114)
8. Bruch, S., Gai, S., & Ingber, A. (2023). **An Analysis of Fusion Functions for Hybrid Retrieval.** ACM TOIS. [arXiv:2210.11934](https://arxiv.org/abs/2210.11934) · [DOI:10.1145/3596512](https://doi.org/10.1145/3596512)
9. Nogueira, R., & Cho, K. (2019). **Passage Re-ranking with BERT.** [arXiv:1901.04085](https://arxiv.org/abs/1901.04085)
10. Zhang, Y., Li, M., Long, D., et al. (2025). **Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models.** [arXiv:2506.05176](https://arxiv.org/abs/2506.05176)
11. Pan, J. J., Wang, J., & Li, G. (2023). **Survey of Vector Database Management Systems.** [arXiv:2310.14021](https://arxiv.org/abs/2310.14021)
12. Gollapudi, S., Karia, N., Sivashankar, V., et al. (2023). **Filtered-DiskANN: Graph Algorithms for Approximate Nearest Neighbor Search with Filters.** WWW 2023. [DOI:10.1145/3543507.3583552](https://doi.org/10.1145/3543507.3583552)
13. Patel, L., Kraft, P., Guestrin, C., & Zaharia, M. (2024). **ACORN: Performant and Predicate-Agnostic Search Over Vector Embeddings and Structured Data.** SIGMOD 2024. [arXiv:2403.04871](https://arxiv.org/abs/2403.04871) · [DOI:10.1145/3654923](https://doi.org/10.1145/3654923)
14. Pace, W., She, C., Xu, L., Jones, W., Lockett, A., Wang, J., & Shah, R. (2025). **Lance: Efficient Random Access in Columnar Storage through Adaptive Structural Encodings.** [arXiv:2504.15247](https://arxiv.org/abs/2504.15247)
15. Rashmiks, A., & Madushanka, T. (2026). **A Comprehensive Empirical Evaluation of Vector Database Systems for Approximate Nearest Neighbor Search: Performance, Quality, and Resource Trade-offs.** [arXiv:2608.12812](https://arxiv.org/abs/2608.12812)
16. Chen, T., Wang, H., Chen, S., et al. (2023/2024). **Dense X Retrieval: What Retrieval Granularity Should We Use?** [arXiv:2312.06648](https://arxiv.org/abs/2312.06648)
17. Qu, R., Tu, R., & Bao, F. (2024). **Is Semantic Chunking Worth the Computational Cost?** [arXiv:2410.13070](https://arxiv.org/abs/2410.13070)
18. Liu, N. F., Lin, K., Hewitt, J., et al. (2024). **Lost in the Middle: How Language Models Use Long Contexts.** TACL 2024. [arXiv:2307.03172](https://arxiv.org/abs/2307.03172)
19. Gao, T., Yen, H., Yu, J., & Chen, D. (2023). **Enabling Large Language Models to Generate Text with Citations.** EMNLP 2023. [arXiv:2305.14627](https://arxiv.org/abs/2305.14627)
20. Bohnet, B., Tran, V. Q., Verga, P., et al. (2022). **Attributed Question Answering: Evaluation and Modeling for Attributed Large Language Models.** [arXiv:2212.08037](https://arxiv.org/abs/2212.08037)
21. Asai, A., Wu, Z., Wang, Y., Sil, A., & Hajishirzi, H. (2024). **Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection.** ICLR 2024. [arXiv:2310.11511](https://arxiv.org/abs/2310.11511)
22. Rajpurkar, P., Jia, R., & Liang, P. (2018). **Know What You Don't Know: Unanswerable Questions for SQuAD.** ACL 2018. [arXiv:1806.03822](https://arxiv.org/abs/1806.03822)
23. Yu, X. V., Min, S., Ren, X., Hajishirzi, H., & Zettlemoyer, L. (2023). **CREPE: Open-Domain Question Answering with False Presuppositions.** ACL 2023. [arXiv:2211.17257](https://arxiv.org/abs/2211.17257)
24. Thakur, N., Reimers, N., Rücklé, A., Srivastava, A., & Gurevych, I. (2021). **BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models.** NeurIPS 2021 Datasets & Benchmarks. [arXiv:2104.08663](https://arxiv.org/abs/2104.08663)
25. Es, S., James, J., Espinosa-Anke, L., & Schockaert, S. (2024). **RAGAS: Automated Evaluation of Retrieval Augmented Generation.** EACL 2024 System Demonstrations. [arXiv:2309.15217](https://arxiv.org/abs/2309.15217) · [DOI:10.18653/v1/2024.eacl-demo.16](https://doi.org/10.18653/v1/2024.eacl-demo.16)
26. Zheng, L., Chiang, W.-L., Sheng, Y., et al. (2023). **Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.** NeurIPS 2023. [arXiv:2306.05685](https://arxiv.org/abs/2306.05685)
27. Zhu, X., Li, J., Liu, Y., Ma, C., & Wang, W. (2024). **A Survey on Model Compression for Large Language Models.** TACL 2024. [arXiv:2308.07633](https://arxiv.org/abs/2308.07633) · [DOI:10.1162/tacl_a_00704](https://doi.org/10.1162/tacl_a_00704)
28. Frantar, E., Ashkboos, S., Hoefler, T., & Alistarh, D. (2023). **GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers.** ICLR 2023. [arXiv:2210.17323](https://arxiv.org/abs/2210.17323)
29. Qwen Team. (2026). **Qwen3.5: Towards Native Multimodal Agents.** Official release. [https://qwen.ai/blog?id=qwen3.5](https://qwen.ai/blog?id=qwen3.5)

## Honest caveats

- Bruch et al. [8] show RRF is parameter-sensitive and a tuned convex combination can outperform it in-domain. RRF is chosen as a training-free baseline and evaluated per retrieval stage.
- LanceDB is an engineering choice within the capability class supported by [11], [13], and [14]; the 2026 benchmark [15] is a preprint and reports trade-offs. Exact filtered search and golden-set recall/latency checks decide whether to enable an ANN index.
- Qwen3.5-9B and GGUF `Q4_K_M` do not have a peer-reviewed paper specific to them; [29] is the official model release and [27]/[28] justify weight quantization generally.
