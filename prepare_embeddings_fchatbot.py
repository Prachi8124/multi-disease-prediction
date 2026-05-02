from docx import Document
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle

# ✅ Step 1: Load knowledge.docx and create chunks
doc = Document('knowledge.docx')
chunks = []

question = None
for para in doc.paragraphs:
    text = para.text.strip()
    if text.startswith("Q:"):
        question = text[2:].strip()
    elif text.startswith("A:"):
        answer = text[2:].strip()
        if question and answer:   # Make sure both exist
            chunk = f"Q: {question} A: {answer}"
            chunks.append(chunk)
            question = None  # Reset for next pair

print(f"✅ Total chunks created: {len(chunks)}")
if chunks:
    print("🔍 Sample chunk:", chunks[0])

# ✅ Step 2: Generate embeddings
model = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = model.encode(chunks, show_progress_bar=True)

# ✅ Step 3: Build FAISS index
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(np.array(embeddings).astype('float32'))

faiss.write_index(index, "static/models/my_index.faiss")

print("✅ FAISS index saved as my_index.faiss")

# ✅ Step 4: Save chunks for lookup
with open('static/models/chunks.pkl', 'wb') as f:
    pickle.dump(chunks, f)
print("✅ Chunks saved to chunks.pkl")

