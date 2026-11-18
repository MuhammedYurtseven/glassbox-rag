Week 5 - Retrieval-Augmented Generation

Retrieval-augmented generation (RAG; Lewis et al., 2020) combines a language model with a retriever. The model's weights are its parametric memory; a document index is a non-parametric memory that can be read at question time.

In the original paper the retriever is DPR (Dense Passage Retrieval): a BERT query encoder and a BERT document encoder map questions and passages into the same vector space. Maximum inner product search over about 21 million Wikipedia passages, each 100 words long, finds the top-k documents. The generator is BART-large. The query encoder and the generator are trained jointly, while the document encoder and the index are kept fixed.

RAG-Sequence uses the same retrieved document for the whole answer; RAG-Token can use a different document for each generated token. Both marginalize over the top-k documents.

Results: RAG set the state of the art on open-domain question answering benchmarks such as Natural Questions, TriviaQA and WebQuestions. Human evaluators judged its generations more factual and more specific than those of a BART baseline.

Index hot-swapping: replacing a 2016 Wikipedia index with a 2018 one let the model answer questions about world leaders who had changed in between, without any retraining. Knowledge can be updated by changing the index instead of the weights.

Modern practice: most RAG systems today are not trained end to end. They split documents into chunks, embed the chunks with a pretrained embedding model, store them in a vector index, and insert the most similar chunks into the prompt of an instruction-tuned LLM, often asking it to cite the chunks it used.
