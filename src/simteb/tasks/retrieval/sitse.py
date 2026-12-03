import mteb
from mteb.abstasks import AbsTaskRetrieval


class SiTSERetrieval(AbsTaskRetrieval):
    """Retrieve human simplifications for a complex Sinhala sentence."""

    metadata = mteb.TaskMetadata(
        name="SiTSERetrieval",
        description=(
            "Retrieve the human-written Sinhala simplifications corresponding to a "
            "complex Sinhala sentence from the SiTSE text-simplification dataset."
        ),
        reference="https://doi.org/10.1145/3723160",
        dataset={
            "path": "sinhala-nlp/SiMTEB-SiTSE",
            "revision": "main",
        },
        type="Retrieval",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["sin-Sinh"],
        main_score="ndcg_at_10",
        domains=["Government", "Written"],
        annotations_creators="human-annotated",
        sample_creation="created",
        prompt={
            "query": "Retrieve simpler Sinhala sentences that preserve the meaning of the complex sentence.",
            "document": "Represent the Sinhala simplification for retrieval.",
        },
        bibtex_citation=(
            "@article{ranathunga2025sitse,\n"
            "  title={SiTSE: Sinhala Text Simplification Dataset and Evaluation},\n"
            "  author={Ranathunga, Surangika and Sirithunga, Rumesh and Rathnayake, Himashi and de Silva, Lahiru and Aluthwala, Thamindu and Peramuna, Saman and Shekhar, Ravi},\n"
            "  journal={ACM Transactions on Asian and Low-Resource Language Information Processing},\n"
            "  year={2025},\n"
            "  doi={10.1145/3723160}\n"
            "}"
        ),
    )
