// Imports
import { Settings, VectorStoreIndex, storageContextFromDefaults } from "llamaindex";
import { SimpleDirectoryReader } from "@llamaindex/readers/directory";
import { ollama, OllamaEmbedding } from "@llamaindex/ollama";

// Configure local LLM + local embeddings
Settings.llm = ollama({ model: process.env.OLLAMA_LLM || "tinyllama" });
Settings.embedModel = new OllamaEmbedding({
  model: process.env.OLLAMA_EMBED || "nomic-embed-text",
});

const DATA_DIR = "./data";
const PERSIST_DIR = "./storage"; // vector + docstore persisted locally

// 1) Loading & ingestion
async function loadDocuments() {
  const reader = new SimpleDirectoryReader();
  return reader.loadData({ directoryPath: DATA_DIR });
}

// 2) Indexing & embedding + 3) Storing (persisted via storageContext)
async function buildIndex(documents) {
  const storageContext = await storageContextFromDefaults({ persistDir: PERSIST_DIR });
  return VectorStoreIndex.fromDocuments(documents, { storageContext });
}

// (Optional) If you want to reload later without re-embedding.
// import { VectorStoreIndex } from "llamaindex";
// const storageContext = await storageContextFromDefaults({ persistDir: PERSIST_DIR });
// const index = await VectorStoreIndex.init({ storageContext });

// 4) Querying
async function query(index, question) {
  const queryEngine = index.asQueryEngine({ similarityTopK: 3 });
  const res = await queryEngine.query({ query: question });
  return res;
}

// Entrypoint 
const question = process.argv.slice(2).join(" ") || "What are the key ideas in these documents?";
const docs = await loadDocuments();
const index = await buildIndex(docs);
const res = await query(index, question);

console.log("\nQ:", question);
console.log("\nAnswer:\n", res.response);
console.log("\nSources:");
for (const s of res.sourceNodes ?? []) {
  console.log("-", s.node?.metadata?.file_name || s.id_);
}