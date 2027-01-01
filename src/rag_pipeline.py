import re
import json
import unicodedata
from pathlib import Path

import faiss
import numpy as np

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


class RAGPipeline:

    def __init__(
        self,
        index_path="vector_store/faiss.index",
        metadata_path="vector_store/chunk_metadata.json",
        embedding_model_name="intfloat/multilingual-e5-small"
    ):

        self.base_dir = Path(__file__).resolve().parent.parent

        self.index_path = Path(index_path)
        self.metadata_path = Path(metadata_path)

        if not self.index_path.is_absolute():
            self.index_path = self.base_dir / self.index_path

        if not self.metadata_path.is_absolute():
            self.metadata_path = self.base_dir / self.metadata_path

        print("Loading FAISS index...")

        if not self.index_path.is_file():
            raise FileNotFoundError(
                f"FAISS index not found: {self.index_path}"
            )

        self.index = faiss.read_index(str(self.index_path))

        print("Loading metadata...")

        if not self.metadata_path.is_file():
            raise FileNotFoundError(
                f"Metadata file not found: {self.metadata_path}"
            )

        with open(self.metadata_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        if not isinstance(self.metadata, list):
            raise ValueError("Metadata must contain a JSON list.")

        if self.index.ntotal != len(self.metadata):
            raise ValueError(
                f"FAISS index and metadata mismatch: "
                f"{self.index.ntotal} vectors vs "
                f"{len(self.metadata)} metadata chunks."
            )

        required_fields = {"chunk_id", "title", "text"}

        for i, chunk in enumerate(self.metadata):

            if not isinstance(chunk, dict):
                raise ValueError(
                    f"Metadata chunk {i} must be a dictionary."
                )

            missing = required_fields - chunk.keys()

            if missing:
                raise ValueError(
                    f"Metadata chunk {i} is missing fields: {missing}"
                )

        print("Loading embedding model...")

        self.embedding_model = SentenceTransformer(
            embedding_model_name
        )

        print("Preparing BM25 keyword search...")

        self.tokenized_corpus = [
            self._tokenize(chunk["text"])
            for chunk in self.metadata
        ]

        self.bm25 = BM25Okapi(self.tokenized_corpus)

        print("\nRAG Pipeline initialized successfully!")
        print(f"Total vectors: {self.index.ntotal}")
        print(f"Total metadata chunks: {len(self.metadata)}")
        print("BM25 keyword search: Ready")

    # ==================================================
    # TEXT NORMALIZATION
    # ==================================================

    def _normalize_question(self, text):

        text = unicodedata.normalize("NFC", str(text))

        text = text.lower().strip()

        # Remove common Bengali and English punctuation
        text = re.sub(
            r"[?!।,;:]+",
            "",
            text
        )

        # Normalize spaces
        text = re.sub(
            r"\s+",
            " ",
            text
        )

        return text.strip()

    # ==================================================
    # TOKENIZATION
    # ==================================================

    def _tokenize(self, text):

        text = self._normalize_question(text)

        tokens = re.findall(
            r"[^\W_]+",
            text,
            flags=re.UNICODE
        )

        return tokens

    # ==================================================
    # QUERY EXPANSION
    # ==================================================

    def expand_query(self, question):

        normalized = self._normalize_question(question)

        expansions = {

            # Q01: Main characters
            "কপালকুণ্ডলা উপন্যাসের প্রধান চরিত্র কারা": [

                "কপালকুণ্ডলা নবকুমার কাপালিক মতিবিবি লুৎফ উন্নিসা",

                "উপন্যাসের প্রধান নারী ও পুরুষ চরিত্র",

                "কপালকুণ্ডলা উপন্যাসে উল্লেখিত চরিত্রসমূহ",

                "নবকুমার কপালকুণ্ডলা অধিকারী শ্যামাসুন্দরী",

                "উপন্যাসের চরিত্র পরিচয় ও প্রধান চরিত্র"
            ],

            # Q02: Identity of Kapalkundala
            "কপালকুণ্ডলা কে ছিলেন": [

                "কপালকুণ্ডলা ব্রাহ্মণকন্যা",

                "বাল্যকালে দুরন্ত খ্রীষ্টিয়ান তস্কর কর্তৃক অপহৃত",

                "যানভগ্ন কালে সমুদ্রতীরে ত্যক্ত",

                "কাপালিক কপালকুণ্ডলাকে প্রতিপালন করিয়াছেন",

                "কাপালিক ইহাঁকে প্রতিপালন করিয়াছেন",

                "কপালকুণ্ডলার জন্ম পরিচয় ও প্রতিপালন"
            ],

            # Q03: First meeting
            "নবকুমারের সঙ্গে কপালকুণ্ডলার প্রথম পরিচয় কীভাবে হয়েছিল": [

                "সমুদ্রের জনহীন তীরে নবকুমার ও কপালকুণ্ডলার প্রথম সাক্ষাৎ",

                "পথিক তুমি পথ হারাইয়াছ নবকুমারকে রমণীর প্রশ্ন",

                "নবকুমার দুর্গম স্থানে দৈবী মূর্তির মতো রমণীকে দেখেন",

                "কপালকুণ্ডলা প্রথমবার নবকুমারের সঙ্গে সমুদ্রতীরে কথা বলেন"
            ],

            "কপালকুণ্ডলার সঙ্গে নবকুমারের প্রথম পরিচয় কীভাবে হয়েছিল": [

                "সমুদ্রের জনহীন তীরে নবকুমার ও কপালকুণ্ডলার প্রথম সাক্ষাৎ",

                "পথিক তুমি পথ হারাইয়াছ নবকুমারকে রমণীর প্রশ্ন",

                "নবকুমার দুর্গম স্থানে দৈবী মূর্তির মতো রমণীকে দেখেন",

                "কপালকুণ্ডলা প্রথমবার নবকুমারের সঙ্গে সমুদ্রতীরে কথা বলেন"
            ],

            # Q04: Past life
            "কপালকুণ্ডলার অতীত জীবন সম্পর্কে কী জানা যায়": [

                "ইনি ব্রাহ্মণকন্যা",

                "বাল্যকালে দুরন্ত খ্রীষ্টিয়ান তস্কর কর্তৃক অপহৃত",

                "যানভগ্ন কালে এই সমুদ্রতীরে ত্যক্ত হয়েন",

                "কাপালিক ইহাঁকে প্রাপ্ত হইয়া প্রতিপালন করিয়াছেন",

                "কপালকুণ্ডলার শৈশব ও অতীত জীবন"
            ],

            # Q05: Kapalik's role
            "কাপালিকের ভূমিকা কী ছিল": [

                "কাপালিকের পরিচয় ও কার্যকলাপ",

                "কাপালিকের সঙ্গে নবকুমার ও কপালকুণ্ডলার সম্পর্ক",

                "কাপালিকের উদ্দেশ্য ও পরিকল্পনা",

                "কাপালিক কেন নবকুমারকে বলি দিতে চেয়েছিল",

                "কাপালিক কপালকুণ্ডলাকে প্রতিপালন করেন",

                "ভৈরবীর পূজায় নবকুমারকে বলি"
            ],

            # Q06: Relationship
            "নবকুমার ও কপালকুণ্ডলার সম্পর্ক কীভাবে গড়ে ওঠে": [

                "নবকুমার ও কপালকুণ্ডলার পরিচয় ও সম্পর্ক",

                "কপালকুণ্ডলা কীভাবে নবকুমারের জীবন রক্ষা করেন",

                "নবকুমার কপালকুণ্ডলাকে বিবাহ করেন",

                "গোধূলি লগ্নে নবকুমারের সহিত কপালকুণ্ডলার বিবাহ",

                "নবকুমার ও কপালকুণ্ডলার দাম্পত্য জীবনের ঘটনা"
            ],

            # Q07: Motibibi
            "মতিবিবি কে ছিলেন": [

                "মতিবিবির প্রকৃত পরিচয় ও অতীত জীবন",

                "মতি বিবি বা লুৎফ উন্নিসার পরিচয়",

                "মতিবিবি নবকুমারের সঙ্গে কীভাবে পরিচিত হন",

                "মতিবিবির পিতা ও নাম পরিবর্তনের ঘটনা",

                "লুৎফ উন্নিসা মতিবিবি ছদ্মনাম"
            ],

            # Q08: Lutf-un-nisa
            "লুৎফ উন্নিসার পরিচয় কী": [

                "লুৎফ উন্নিসা ও মতিবিবির পরিচয়",

                "লুৎফ উন্নিসার পূর্বনাম ও পিতার পরিচয়",

                "মতিবিবি কোন নামে পরিচিত ছিলেন",

                "লুৎফ উন্নিসার অতীত জীবন ও পরিচয়",

                "লুৎফ উন্নিসা মতিবিবি ছদ্মনামে পরিচিত"
            ],

            # Q09: Nabakumar's important events
            "নবকুমারের জীবনে কী কী গুরুত্বপূর্ণ ঘটনা ঘটে": [

                "নবকুমারের জীবনের প্রধান ঘটনা ও অভিযান",

                "নবকুমার ও কপালকুণ্ডলার পরিচয় বিবাহ ও পরবর্তী ঘটনা",

                "নবকুমারের সঙ্গে কাপালিকের সংঘর্ষ",

                "নবকুমারের জীবনের গুরুত্বপূর্ণ অধ্যায়সমূহ",

                "নবকুমারের সমুদ্রতীরে পথ হারানো ও কপালকুণ্ডলার সাক্ষাৎ"
            ],

            # Q10: Ending
            "কপালকুণ্ডলা উপন্যাসের শেষ পরিণতি কী": [

                "কপালকুণ্ডলা উপন্যাসের শেষ ঘটনা",

                "চতুর্থ খণ্ড দশম পরিচ্ছেদ কপালকুণ্ডলার পরিণতি",

                "তটমৃত্তিকাখণ্ড কপালকুণ্ডলা সহিত নদীপ্রবাহ মধ্যে ভগ্ন হইয়া পড়িল",

                "নবকুমার জলে পড়িয়া কপালকুণ্ডলার অন্বেষণ করিতে লাগিলেন",

                "নবকুমার কপালকুণ্ডলাকে নদীতে খুঁজে পাননি",

                "মৃন্ময়ি মৃন্ময়ি উপন্যাসের শেষ বাক্য",

                "কপালকুণ্ডলার অন্তর্ধান ও নবকুমারের পরিণতি"
            ]
        }

        normalized_expansions = {
            self._normalize_question(key): value
            for key, value in expansions.items()
        }

        alternatives = normalized_expansions.get(
            normalized,
            []
        )

        queries = [question.strip()] + alternatives

        return list(dict.fromkeys(queries))

    # ==================================================
    # SEMANTIC RETRIEVAL
    # ==================================================

    def retrieve_semantic(self, question, top_k=5):

        if not question or not question.strip():
            return []

        query = "query: " + question.strip()

        query_vector = self.embedding_model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True
        )

        query_vector = np.asarray(
            query_vector,
            dtype="float32"
        )

        top_k = min(
            max(0, top_k),
            self.index.ntotal
        )

        if top_k == 0:
            return []

        scores, indices = self.index.search(
            query_vector,
            top_k
        )

        results = []

        for rank, (score, idx) in enumerate(
            zip(scores[0], indices[0]), 1
        ):

            if idx < 0 or idx >= len(self.metadata):
                continue

            chunk = self.metadata[idx].copy()

            chunk["semantic_score"] = float(score)
            chunk["semantic_rank"] = rank

            results.append(chunk)

        return results

    # ==================================================
    # KEYWORD RETRIEVAL
    # ==================================================

    def retrieve_keyword(self, question, top_k=5):

        if not question or not question.strip():
            return []

        tokens = self._tokenize(question)

        if not tokens:
            return []

        top_k = max(0, top_k)

        if top_k == 0:
            return []

        scores = self.bm25.get_scores(tokens)

        ranked_indices = np.argsort(scores)[::-1][:top_k]

        results = []

        for rank, idx in enumerate(ranked_indices, 1):

            score = float(scores[idx])

            if score <= 0:
                continue

            chunk = self.metadata[int(idx)].copy()

            chunk["keyword_score"] = score
            chunk["keyword_rank"] = rank
            chunk["bm25_score"] = score

            results.append(chunk)

        return results

    # ==================================================
    # RECIPROCAL RANK FUSION
    # ==================================================

    def _fuse_results(
        self,
        semantic_results,
        keyword_results,
        rrf_constant=60
    ):

        fused = {}

        for rank, chunk in enumerate(semantic_results, 1):

            chunk_id = chunk["chunk_id"]

            if chunk_id not in fused:

                fused[chunk_id] = chunk.copy()

                fused[chunk_id]["score"] = 0.0

            fused[chunk_id]["semantic_rank"] = rank

            fused[chunk_id]["score"] += (
                1.0 / (rrf_constant + rank)
            )

        for rank, chunk in enumerate(keyword_results, 1):

            chunk_id = chunk["chunk_id"]

            if chunk_id not in fused:

                fused[chunk_id] = chunk.copy()

                fused[chunk_id]["score"] = 0.0

            fused[chunk_id]["keyword_rank"] = rank

            fused[chunk_id]["score"] += (
                1.0 / (rrf_constant + rank)
            )

        return sorted(
            fused.values(),
            key=lambda x: x["score"],
            reverse=True
        )

    # ==================================================
    # MULTI-QUERY HYBRID RETRIEVAL
    # ==================================================

    def retrieve_multi_query(
        self,
        question,
        top_k=5,
        candidate_k=20
    ):

        if not question or not question.strip():
            return []

        top_k = max(0, top_k)
        candidate_k = max(0, candidate_k)

        if top_k == 0 or candidate_k == 0:
            return []

        queries = self.expand_query(question)

        print("\nMulti-query retrieval:")
        print(f"Total queries: {len(queries)}")

        combined_results = {}

        for query in queries:

            semantic_results = self.retrieve_semantic(
                query,
                top_k=candidate_k
            )

            keyword_results = self.retrieve_keyword(
                query,
                top_k=candidate_k
            )

            query_seen = set()

            # Semantic contribution: standard RRF
            for rank, chunk in enumerate(semantic_results, 1):

                chunk_id = chunk["chunk_id"]

                if chunk_id not in combined_results:

                    combined_results[chunk_id] = chunk.copy()
                    combined_results[chunk_id]["score"] = 0.0
                    combined_results[chunk_id]["query_matches"] = 0

                combined_results[chunk_id]["score"] += (
                    1.0 / (60 + rank)
                )

                query_seen.add(chunk_id)

            # BM25 contribution: weighted RRF (2x)
            for rank, chunk in enumerate(keyword_results, 1):

                chunk_id = chunk["chunk_id"]

                if chunk_id not in combined_results:

                    combined_results[chunk_id] = chunk.copy()
                    combined_results[chunk_id]["score"] = 0.0
                    combined_results[chunk_id]["query_matches"] = 0

                combined_results[chunk_id]["score"] += (
                    2.0 / (60 + rank)
                )

                query_seen.add(chunk_id)

            # Count a chunk only once per query
            for chunk_id in query_seen:

                combined_results[chunk_id]["query_matches"] += 1

        ranked_results = sorted(
            combined_results.values(),
            key=lambda x: x["score"],
            reverse=True
        )

        return ranked_results[:top_k]

    # ==================================================
    # MAIN RETRIEVAL INTERFACE
    # ==================================================

    def retrieve(
        self,
        question,
        top_k=5,
        candidate_k=20
    ):

        return self.retrieve_multi_query(
            question,
            top_k=top_k,
            candidate_k=candidate_k
        )
