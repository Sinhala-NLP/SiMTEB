# SiMTEB task manifest

| Category | Task | Input | Output / gold signal | Source paper/resource |
|---|---|---|---|---|
| Classification | SOLDClassification | Sinhala social-media post | OFF / NOT | SOLD: Sinhala Offensive Language Dataset |
| Classification | SinhalaNewsClassification | Sinhala news text | 5-way news category | Sinhala Text Classification: Observations from the Perspective of a Resource Poor Language |
| Classification | SinhalaMisinformationClassification | Sinhala document | CREDIBLE / FALSE / PARTIAL / UNCERTAIN | A Corpus and Machine Learning Models for Fake News Classification in Sinhala |
| Classification | SIB200Classification | Sinhala sentence | 7-way topic | SIB-200 |
| Clustering | NSinaCategoryClustering | Sinhala news article | NSina news category | NSina: A News Corpus for Sinhala |
| Clustering | SIB200ClusteringS2S | Sinhala sentence | SIB200 topic cluster | SIB-200 |
| Pair Classification | SinhalaHeadlinePrediction | article + candidate headline | match / non-match | Sinhala Encoder-only Language Models and Evaluation (SINHALA-GLUE) |
| Pair Classification | SinhalaContextualSentiment | article + reader comment | negative / neutral / positive | Sinhala Encoder-only Language Models and Evaluation (SINHALA-GLUE) |
| Regression | SinhalaEnglishQEDA | Sinhala source + English MT | DA quality score | MLQE-PE / WMT QE |
| Regression | SinhalaEnglishQEHTER | Sinhala source + English MT | HTER / post-editing effort | MLQE-PE / WMT QE |
| STS | MUSTSSinhalaSTS | Sinhala sentence pair | semantic-similarity score | MUSTS |
| Bitext Mining | FloresSinhalaEnglishBitextMining | Sinhala / English pools | aligned pair | FLORES-200 / NLLB |
| Bitext Mining | PaliSinhalaBitextMining | Pali / Sinhala pools | aligned pair | SinGen Pali-Sinhala resource |
| Bitext Mining | TamSiParaBitextMining | Tamil / Sinhala pools | aligned pair | TamSiPara |
| Bitext Mining | EnSiTaSinhalaEnglishBitextMining | Sinhala / English pools | aligned pair | EnSiTa |
| Bitext Mining | EnSiTaSinhalaTamilBitextMining | Sinhala / Tamil pools | aligned pair | EnSiTa |
| Retrieval | NSinaHeadlineRetrieval | Sinhala headline | matching article | NSina |
| Retrieval | XLSumSinhalaRetrieval | human-written summary | source article | XL-Sum |
| Retrieval | M2DSSinhalaRetrieval | multi-document summary | source article set | M2DS |
| Retrieval | SiTSERetrieval | complex Sinhala sentence | its human simplifications | SiTSE |
| Reranking | M2DSSinhalaReranking | summary + fixed candidate docs | rank source docs highest | M2DS |
| Reranking | XLSumSinhalaReranking | summary + fixed candidate docs | rank source article highest | XL-Sum |
| Reranking | SiTSEReranking | complex sentence + candidate simplifications | rank human simplifications highest | SiTSE |
| Multilabel Classification | SalAngaBhavaAspectClassification | native Sinhala review | set of aspects | SalAngaBhava |
| Multilabel Classification | SinhalaEntityTypeClassification | Sinhala news sentence | subset of PER/ORG/LOC | Ananya NER / SINHALA-GLUE |

## Notes

- M2DS is not used for clustering because its related-article groups overlap.
- The unavailable original relatedness labels from Kadupitiya et al. are not used.
- SIB200 contributes separate Classification and Clustering tasks from one published resource.
- SiTSE contributes Retrieval and Reranking, not STS; its complex/simple pairs are treated as relevance relations rather than graded similarity labels.
