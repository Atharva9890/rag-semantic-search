# Vector Search and Embeddings

Vector search finds items by meaning rather than exact keyword match. Text
(or images, or audio) gets converted into a fixed-length numeric vector -
an embedding - by a model trained so that semantically similar inputs end
up close together in that vector space. Searching then becomes a nearest-
neighbor problem: embed the query the same way, and find the stored
vectors closest to it.

## Distance Metrics

"Closest" needs a definition. Cosine similarity measures the angle between
two vectors and ignores their magnitude, which makes it a good fit for
text embeddings where length differences between documents shouldn't
matter as much as their direction in the embedding space. Euclidean
distance and dot product are the other common choices; dot product on
normalized vectors is mathematically equivalent to cosine similarity,
which is why libraries like FAISS often normalize vectors up front and
then just use a plain inner-product index.

## Exact vs. Approximate Search

An exact nearest-neighbor search compares the query against every stored
vector, which is correct at any scale but gets slow as the collection
grows into the millions. Approximate nearest neighbor (ANN) indexes -
IVF, HNSW, and similar structures - trade a small amount of accuracy for
much better speed by only comparing the query against a subset of likely
candidates. That tradeoff only pays off once there's enough data for the
index to build a meaningful structure around; an approximate index built
on a handful of rows can end up worse than useless, since it may not even
examine the right candidates.

## Chunking

Embedding models have a limited input length, and a single embedding for
an entire long document tends to blur together too many different ideas to
be useful for retrieval. The usual fix is chunking: splitting documents
into smaller, overlapping pieces before embedding each one separately.
The overlap matters because it stops a sentence that happens to fall
exactly on a chunk boundary from being split in a way that strips it of
the context needed to understand it.

## Retrieval-Augmented Generation

RAG combines vector search with a language model: retrieve the most
relevant chunks for a question, then ask the model to answer using only
that retrieved context instead of its own training data. This grounds the
model's answers in specific, checkable source material and lets it answer
questions about content it was never trained on, at the cost of being only
as good as the retrieval step that feeds it.
