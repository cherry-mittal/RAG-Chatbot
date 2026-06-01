import chromadb
from chromadb.config import Settings
from typing import Dict, List, Optional
from pathlib import Path
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from chromadb.api.types import EmbeddingFunction, Documents, Embeddings
from openai import OpenAI


def discover_chroma_backends() -> Dict[str, Dict[str, str]]:
    """Discover available ChromaDB backends in the project directory"""
    backends = {}
    current_dir = Path(".")
    
    # Look for ChromaDB directories
    # TODO: Create list of directories that match specific criteria (directory type and name pattern)
    chroma_dirs = [d for d in current_dir.iterdir() if d.is_dir() and "chroma" in d.name.lower()]
    
    # TODO: Loop through each discovered directory
    for chroma_dir in chroma_dirs:
        # TODO: Wrap connection attempt in try-except block for error handling
        try:
            # TODO: Initialize database client with directory path and configuration settings
            client = chromadb.PersistentClient(path=str(chroma_dir), settings = Settings(anonymized_telemetry=False))
            
            # TODO: Retrieve list of available collections from the database
            collection = client.list_collections()
            
            # TODO: Loop through each collection found
            for coll in collection:
                collection_name = coll if isinstance(coll, str) else coll.name
                # TODO: Create unique identifier key combining directory and collection names
                key = f"{chroma_dir.name}/{collection_name}"
                try:
                    doc_count = coll.count()
                except Exception:
                    doc_count = "N/A"
                
                # TODO: Build information dictionary containing:
                backends[key] = {
                    # TODO: Store directory path as string
                    "directory": str(chroma_dir),
                    # TODO: Store collection name
                    "collection_name" : collection_name,
                    # TODO: Create user-friendly display name
                    "display_name": f"{chroma_dir.name} → {collection_name} ({doc_count} docs)",
                    # TODO: Get document count with fallback for unsupported operations
                    "doc_count": str(doc_count)
                }
                # TODO: Add collection information to backends dictionary
        
        # TODO: Handle connection or access errors gracefully
        except Exception as e:
            # TODO: Create fallback entry for inaccessible directories
            backends[chroma_dir.name] = {
            # TODO: Include error information in display name with truncation
                "display_name": f"{chroma_dir.name} (error: {str(e)[:50]})",
            # TODO: Set appropriate fallback values for missing information
                "directory": str(chroma_dir),
                "collection_name": "",
                "doc_count": 0
            }

    # TODO: Return complete backends dictionary with all discovered collections
    return backends

def initialize_rag_system(chroma_dir: str, collection_name: str, openai_key: str):
    """Initialize the RAG system with specified backend (cached for performance)"""
    embedding_fn = VocareumEmbeddingFunction(api_key=openai_key, model_name="text-embedding-3-small")
    # TODO: Create a chomadb persistentclient
    client = chromadb.PersistentClient(path=chroma_dir, settings=Settings(anonymized_telemetry=False))
    # TODO: Return the collection with the collection_name
    return (client.get_collection(collection_name, embedding_function=embedding_fn), True, "")

def retrieve_documents(collection, query: str, n_results: int = 3, 
                      mission_filter: Optional[str] = None) -> Optional[Dict]:
    """Retrieve relevant documents from ChromaDB with optional filtering"""

    # TODO: Initialize filter variable to None (represents no filtering)
    where_filter = None
    
    # TODO: Check if filter parameter exists and is not set to "all" or equivalent
    if mission_filter and mission_filter.lower() not in ("all", ""):
    # TODO: If filter conditions are met, create filter dictionary with appropriate field-value pairs
        where_filter = {"mission": mission_filter}
    
    # TODO: Execute database query with the following parameters:
    results = collection.query(
        # TODO: Pass search query in the required format
        query_texts = [query],
        # TODO: Set maximum number of results to return
        n_results = n_results,
        # TODO: Apply conditional filter (None for no filtering, dictionary for specific filtering)
        where = where_filter
    )

    # TODO: Return query results to caller
    return results

def format_context(documents: List[str], metadatas: List[Dict]) -> str:
    """Format retrieved documents into context"""
    if not documents:
        return ""
    
    # TODO: Initialize list with header text for context section
    context_parts = ["=== RELEVANT CONTEXT ==="]

    # TODO: Loop through paired documents and their metadata using enumeration
    for i, (doc, meta) in enumerate(zip(documents, metadatas), start=1):
        # TODO: Extract mission information from metadata with fallback value
        mission = meta.get("mission", "unknown")
        # TODO: Clean up mission name formatting (replace underscores, capitalize)
        mission = mission.replace("_", " ").title()
        # TODO: Extract source information from metadata with fallback value  
        source = meta.get("source", "unknown")
        # TODO: Extract category information from metadata with fallback value
        category = meta.get("category", "unknown")
        # TODO: Clean up category name formatting (replace underscores, capitalize)
        category = category.replace("_", " ").title()
        # TODO: Create formatted source header with index number and extracted information
        header = f"[Source {i}] Mission: {mission} | File: {source} | Category: {category}"
        # TODO: Add source header to context parts list
        context_parts.append(header)
        # TODO: Check document length and truncate if necessary
        max_length = 800
        if len(doc) > max_length:
            doc = doc[:max_length] + "... [truncated]"
        context_parts.append(doc)
        # TODO: Add truncated or full document content to context parts list

    # TODO: Join all context parts with newlines and return formatted string
    return "\n".join(context_parts)


class VocareumEmbeddingFunction(EmbeddingFunction):
    def __init__(self, api_key: str, model_name: str = "text-embedding-3-small"):
        self.client = OpenAI(
            api_key=api_key,
            base_url="https://openai.vocareum.com/v1"  # ✅ Vocareum proxy
        )
        self.model_name = model_name

    def __call__(self, input: Documents) -> Embeddings:
        response = self.client.embeddings.create(
            input=input,
            model=self.model_name
        )
        return [item.embedding for item in response.data]