#!/usr/bin/env python3
"""
ChromaDB Embedding Pipeline for NASA Space Mission Data - Text Files Only

This script reads parsed text data from various NASA space mission folders and creates
a permanent ChromaDB collection with OpenAI embeddings for RAG applications.
Optimized to process only text files to avoid duplication with JSON versions.

Supported data sources:
- Apollo 11 extracted data (text files only)
- Apollo 13 extracted data (text files only)
- Apollo 11 Textract extracted data (text files only)
- Challenger transcribed audio data (text files only)
"""

import os
import json
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import chromadb
from chromadb.config import Settings
import openai
from openai import OpenAI
import hashlib
import re
import time
from datetime import datetime
import argparse
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('chroma_embedding_text_only.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class ChromaEmbeddingPipelineTextOnly:
    """Pipeline for creating ChromaDB collections with OpenAI embeddings - Text files only"""
    
    def __init__(self, 
                 openai_api_key: str,
                 chroma_persist_directory: str = "./chroma_db",
                 collection_name: str = "nasa_space_missions_text",
                 embedding_model: str = "text-embedding-3-small",
                 chunk_size: int = 1000,
                 chunk_overlap: int = 200):
        """
        Initialize the embedding pipeline
        
        Args:
            openai_api_key: OpenAI API key
            chroma_persist_directory: Directory to persist ChromaDB
            collection_name: Name of the ChromaDB collection
            embedding_model: OpenAI embedding model to use
            chunk_size: Maximum size of text chunks
            chunk_overlap: Overlap between chunks
        """
        #Initialize OpenAI client
        self.client = OpenAI(base_url="https://openai.vocareum.com/v1", api_key = openai_api_key)
        # Store configuration parameters
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        # Initialize ChromaDB client
        self.chroma_client = chromadb.PersistentClient(path=chroma_persist_directory)
        # Create or get collection
        self.embedding_function = OpenAIEmbeddingFunction(api_key = openai_api_key, model_name = self.embedding_model)
        self.collection = self.chroma_client.get_or_create_collection(name=self.collection_name, embedding_function=self.embedding_function)
    
    def chunk_text(self, text: str, metadata: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
        """
        Split text into chunks with metadata
        
        Args:
            text: Text to chunk
            metadata: Base metadata for the text
            
        Returns:
            List of (chunk_text, chunk_metadata) tuples
        """
        
        # Handle short texts that don't need chunking
        if len(text.strip()) <= self.chunk_size:
            return [(text, {**metadata, 'chunk_index': 0, 'total_chunks': 1})]
        
        # Implement chunking logic with overlap
        lines = [l for l in text.splitlines() if l.strip()]

        chunks : List[Tuple[str, Dict[str, Any]]] = []
        chunk_index = 0
        buf: List[str] = []
        buf_len = 0

        for line in lines:
            line_len = len(line)
            if buf and (buf_len + line_len > self.chunk_size):
                chunks.append(('\n'.join(buf), {**metadata, 'chunk_index': chunk_index}))
                chunk_index += 1

                overlap_lines : List[str] = []
                overlap_len = 0
                for prev_lines in reversed(buf):
                    if overlap_len + len(prev_lines) > self.chunk_overlap:
                        break
                    overlap_lines.insert(0, prev_lines)
                    overlap_len += len(prev_lines)
                
                buf = overlap_lines
                buf_len += line_len

            buf.append(line)
            buf_len += line_len
        
        if buf:
            chunks.append(('\n'.join(buf), {**metadata, 'chunk_index': chunk_index}))

        total = len(chunks)
        return [(t, {**m, 'total_chunks': total}) for t, m in chunks]
        


    def check_document_exists(self, doc_id: str) -> bool:
        """
        Check if a document with the given ID already exists in the collection
        
        Args:
            doc_id: Document ID to check
            
        Returns:
            True if document exists, False otherwise
        """
        # TODO: Query collection for document ID

        # TODO: Return True if exists, False otherwise
        pass
    
    def update_document(self, doc_id: str, text: str, metadata: Dict[str, Any]) -> bool:
        """
        Update an existing document in the collection
        
        Args:
            doc_id: Document ID to update
            text: New text content
            metadata: New metadata
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Get new embedding
            embedding = self.get_embedding(text)
            
            # Update the document
            self.collection.update(
                ids=[doc_id],
                documents=[text],
                metadatas=[metadata],
                embeddings=[embedding]
            )
            logger.debug(f"Updated document: {doc_id}")
            return True
        except Exception as e:
            logger.error(f"Error updating document {doc_id}: {e}")
            return False
    
    def delete_documents_by_source(self, source_pattern: str) -> int:
        """
        Delete all documents from a specific source (useful for re-processing files)
        
        Args:
            source_pattern: Pattern to match source names
            
        Returns:
            Number of documents deleted
        """
        try:
            # Get all documents
            all_docs = self.collection.get()
            
            # Find documents matching the source pattern
            ids_to_delete = []
            for i, metadata in enumerate(all_docs['metadatas']):
                if source_pattern in metadata.get('source', ''):
                    ids_to_delete.append(all_docs['ids'][i])
            
            if ids_to_delete:
                self.collection.delete(ids=ids_to_delete)
                logger.info(f"Deleted {len(ids_to_delete)} documents matching source pattern: {source_pattern}")
                return len(ids_to_delete)
            else:
                logger.info(f"No documents found matching source pattern: {source_pattern}")
                return 0
                
        except Exception as e:
            logger.error(f"Error deleting documents by source: {e}")
            return 0
    
    def get_file_documents(self, file_path: Path) -> List[str]:
        """
        Get all document IDs for a specific file
        
        Args:
            file_path: Path to the file
            
        Returns:
            List of document IDs for the file
        """
        try:
            source = file_path.stem
            mission = self.extract_mission_from_path(file_path)
            
            # Get all documents
            all_docs = self.collection.get()
            
            # Find documents from this file
            file_doc_ids = []
            for i, metadata in enumerate(all_docs['metadatas']):
                if (metadata.get('source') == source and 
                    metadata.get('mission') == mission):
                    file_doc_ids.append(all_docs['ids'][i])
            
            return file_doc_ids
            
        except Exception as e:
            logger.error(f"Error getting file documents: {e}")
            return []
    
    def get_embedding(self, text: str) -> List[float]:
        """
        Get OpenAI embedding for text
        
        Args:
            text: Text to embed
            
        Returns:
            Embedding vector
        """
        #  Call OpenAI embeddings API
        # Return embedding vector
        # Add error handling
        try:
            response = self.client.embeddings.create(input=text, model=self.embedding_model)
            embedding = [item.embedding for item in response.data]
            return embedding
        except Exception as e:
            logger.error(f"  Embedding error: {e}")
            return []
        

    def generate_document_id(self, file_path: Path, metadata: Dict[str, Any]) -> str:
        """
        Generate stable document ID based on file path and chunk position
        This allows for document updates without changing IDs
        """
        #  Create consistent ID format
        #  Use mission, source, and chunk_index
        # Format: mission_source_chunk_0001
        mission = metadata.get('mission', 'unknown')
        source = metadata.get('source', file_path.stem)
        chunk_index = metadata.get('chunk_index', 0)
        return f"{mission}_{source}_chunk_{chunk_index:04d}"
    
    def process_text_file(self, file_path: Path) -> List[Tuple[str, Dict[str, Any]]]:
        """
        Process plain text files with enhanced metadata extraction
        
        Args:
            file_path: Path to text file
            
        Returns:
            List of (text, metadata) tuples
        """
        try:
            with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
                content = f.read()
            
            if not content.strip():
                logger.warning(f"Empty file skipped: {file_path.name}")
                return []
            
            doc_category = self.extract_document_category_from_filename(file_path.name)
            print(f"=================={doc_category}")
            # Enhanced metadata extraction
            metadata = {
                'source': file_path.stem,
                'file_path': str(file_path),
                'file_type': 'text',
                'content_type': 'full_text',
                'mission': self.extract_mission_from_path(file_path),
                'data_type': self.extract_data_type_from_path(file_path),
                'document_category': doc_category,
                'file_size': len(content),
                'processed_timestamp': datetime.now().isoformat()
            }
            
            clean = self.clean_text(content, doc_category)

            chunks = self.chunk_text(clean, metadata)
            logger.info(f"  {file_path.name}: {len(chunks)} chunks "
                        f"(category: {doc_category})")
            
            return chunks
            
        except Exception as e:
            logger.error(f"Error processing text file {file_path}: {e}", exc_info=True)
            return []
        
    def clean_text(self, text: str, doc_category: str) -> str:
        
        for phrase in ['NATIONAL AERONAUTICS AND SPACE ADMINISTRATION','MANNED SPACECRAFT CENTER']:
            text = text.replace(phrase, '')
        
        text = re.sub(r'^---\s*PAGE\s+\d+\s*---\s*$', '', text, flags=re.MULTILINE)

        if doc_category in ('command_module', 'technical', 'public_affairs_officer','mission_audio', 'complete_document', 'general_document'):
            for phrase in ['APOLLO 11 - ONBOARD VOICE TRANSCRIPTION',
                            'APOLLO 11 - AIR-TO-GROUND VOICE TRANSCRIPTION',
                            'APOLLO 11 - SPACECRAFT COMMENTARY',
                            'APOLLO 11 - MISSION COMMENTARY',
                            'APOLLO 13 - ONBOARD VOICE TRANSCRIPTION',
                            'APOLLO 13 - TECHNICAL AIR-TO-GROUND VOICE TRANSCRIPTION',
                            'APOLLO 13 MISSION COMMENTARY','(GOSS NET 1)','UNCLASSIFIED','CONFIDENTIAL']:
                text = text.replace(phrase, '')
            text = re.sub(r'^[»>*\s]*END\s+OF\s+TAPE[<*\s]*$', '', text, flags=re.MULTILINE)
            text = re.sub(r'^DAY\s+\d+\s*$',                    '', text, flags=re.MULTILINE | re.IGNORECASE)
            text = re.sub(r'^(Tape\s+\d+/\d+\s*-\s*)?Page\s+\d+\s*$', '', text, flags=re.MULTILINE)
            text = re.sub(r'^(MC\s+)?\d+/\d+\s*$',              '', text, flags=re.MULTILINE)

        elif doc_category == 'flight_plan':
            for phrase in ['FLIGHT PLANNING BRANCH','MSC Form 29 (May 69)','JULY 1, 1969','MISSION',
                            'EDITION','DAY/REV','MCC-H','FLIGHT PLAN','NOTES','UPDATE']:
                text = text.replace(phrase, '')
            
            text = re.sub(r'^APOLLO 11\s*$',                     '', text, flags=re.MULTILINE)
            text = re.sub(r'^FINAL\s*$',                         '', text, flags=re.MULTILINE)
            text = re.sub(r'^\d+-\d+\s*$',                       '', text, flags=re.MULTILINE)
            text = re.sub(r'^\d+/(TLC|LO|TEC|ENTRY)\s*$',        '', text, flags=re.MULTILINE | re.IGNORECASE)
            text = re.sub(r'^\(?\d{3,4}\s+EDT\)?\s*$',           '', text, flags=re.MULTILINE | re.IGNORECASE)
            text = re.sub(r'^Revision\s+[A-Z]\s*$',              '', text, flags=re.MULTILINE | re.IGNORECASE)
            text = re.sub(r'^\d+:\d{2}\s*-\s*\d+:\d{2}\s*$',    '', text, flags=re.MULTILINE)

        elif doc_category in ('nasa_archive', 'mission_report', 'technical_report'):
            for phrase in ['Ground elapsed time','Lunar revolution count',]:
                text = text.replace(phrase, '')

            text = re.sub(r'^(i{1,3}|iv|vi{0,3}|ix|x{1,3}|xi{1,2})\s*$',               '', text, flags=re.MULTILINE | re.IGNORECASE)
            text = re.sub(r'^.{5,60}\s{2,}\d{1,4}\s*$',                                  '', text, flags=re.MULTILINE)
            text = re.sub(r'^Figure\s+[\d\-]+\.\s*[-–]\s*(Continued|Concluded)\.?\s*$',  '', text, flags=re.MULTILINE | re.IGNORECASE)
            text = re.sub(r'^(Day|Night)\s*$',                                            '', text, flags=re.MULTILINE | re.IGNORECASE)

        text = re.sub(r'\n{3,}', '\n\n', text)
        return text.strip()
    
    
    def extract_mission_from_path(self, file_path: Path) -> str:
        """Extract mission name from file path"""
        path_str = str(file_path).lower()
        if 'apollo11' in path_str or 'apollo_11' in path_str:
            return 'apollo_11'
        elif 'apollo13' in path_str or 'apollo_13' in path_str:
            return 'apollo_13'
        elif 'challenger' in path_str:
            return 'challenger'
        else:
            return 'unknown'
    
    def extract_data_type_from_path(self, file_path: Path) -> str:
        """Extract data type from file path"""
        path_str = str(file_path).lower()
        if 'transcript' in path_str:
            return 'transcript'
        elif 'textract' in path_str:
            return 'textract_extracted'
        elif 'audio' in path_str:
            return 'audio_transcript'
        elif 'flight_plan' in path_str:
            return 'flight_plan'
        else:
            return 'document'
    
    def extract_document_category_from_filename(self, filename: str) -> str:
        """Extract document category from filename for better organization"""
        filename_lower = filename.lower()
        
        # Apollo transcript types
        if 'pao' in filename_lower:
            return 'public_affairs_officer'
        elif 'cm' in filename_lower:
            return 'command_module'
        elif 'tec' in filename_lower:
            return 'technical'
        elif 'flight_plan' in filename_lower:
            return 'flight_plan'
        
        # Challenger audio segments
        elif 'mission_audio' in filename_lower:
            return 'mission_audio'
        
        # NASA archive documents
        elif 'ntrs' in filename_lower:
            return 'nasa_archive'
        elif '19900066485' in filename_lower:
            return 'technical_report'
        elif '19710015566' in filename_lower:
            return 'mission_report'
        
        # General categories
        elif 'full_text' in filename_lower:
            return 'complete_document'
        else:
            return 'general_document'
    
    def scan_text_files_only(self, base_path: str) -> List[Path]:
        """
        Scan data directories for text files only (avoiding JSON duplicates)
        
        Args:
            base_path: Base directory path
            
        Returns:
            List of text file paths to process
        """
        base_path = Path(base_path)
        files_to_process = []
        
        # Define directories to scan
        data_dirs = [
            'apollo11',
            'apollo13',
            'challenger'
        ]
        
        for data_dir in data_dirs:
            dir_path = base_path / data_dir
            if dir_path.exists():
                logger.info(f"Scanning directory: {dir_path}")
                
                # Find only text files
                text_files = list(dir_path.glob('**/*.txt'))
                files_to_process.extend(text_files)
                logger.info(f"Found {len(text_files)} text files in {data_dir}")
        
        # Filter out unwanted files
        filtered_files = []
        for file_path in files_to_process:
            # Skip system files and summaries
            if (file_path.name.startswith('.') or 
                'summary' in file_path.name.lower() or
                file_path.suffix.lower() != '.txt'):
                continue
            filtered_files.append(file_path)
        
        logger.info(f"Total text files to process: {len(filtered_files)}")
        
        # Log file breakdown by mission
        mission_counts = {}
        for file_path in filtered_files:
            mission = self.extract_mission_from_path(file_path)
            mission_counts[mission] = mission_counts.get(mission, 0) + 1
        
        logger.info("Files by mission:")
        for mission, count in mission_counts.items():
            logger.info(f"  {mission}: {count} files")
        
        return filtered_files
    
    def add_documents_to_collection(self, documents: List[Tuple[str, Dict[str, Any]]], 
                                   file_path: Path, batch_size: int = 50, 
                                   update_mode: str = 'skip') -> Dict[str, int]:
        """
        Add documents to ChromaDB collection in batches with update handling
        
        Args:
            documents: List of (text, metadata) tuples
            file_path: Path to the source file
            batch_size: Number of documents to process in each batch
            update_mode: How to handle existing documents:
                        'skip' - skip existing documents
                        'update' - update existing documents
                        'replace' - delete all existing documents from file and re-add
            
        Returns:
            Dictionary with counts of added, updated, and skipped documents
        """
        if not documents:
            return {'added': 0, 'updated': 0, 'skipped': 0}
        
        stats = {'added': 0, 'updated': 0, 'skipped': 0}
        
        # Handle different update modes (skip, update, replace)
        if update_mode == 'replace':
            existing_ids = self.get_file_documents(file_path)
            if existing_ids:
                self.collection.delete(ids=existing_ids)
                logger.info(f"  Replaced {len(existing_ids)} existing chunks "
                            f"for {file_path.name}")
        

        # Process documents in batches
        for batch_start in range(0, len(documents), batch_size):
            batch = documents[batch_start : batch_start+batch_size]

            batch_ids   = [self.generate_document_id(file_path, meta) for _, meta in batch]
            batch_texts = [text for text, _ in batch]
            batch_metas = [meta for _, meta in batch]

            if update_mode in ('skip', 'update'):
                existing = self.collection.get(ids=batch_ids)
                existing_id_set = set(existing['ids'])
            else:
                existing_id_set = set()

            new_ids, new_texts, new_metas = [], [], []

            for doc_id, text, meta in zip(batch_ids, batch_texts, batch_metas):
                doc_id = self.generate_document_id(file_path, meta)

                if doc_id in existing_id_set:
                    if update_mode == 'update':
                        new_ids.append(doc_id)
                        new_texts.append(text)
                        new_metas.append(meta)
                    else:  # skip
                        stats['skipped'] += 1
                else:
                    new_ids.append(doc_id)
                    new_texts.append(text)
                    new_metas.append(meta)

            if not new_ids:
                continue

            try:
                response = self.client.embeddings.create(input=new_texts, model=self.embedding_model)
                new_embeddings = [item.embedding for item in response.data]
            except Exception as e:
                logger.error(f"  Embedding error for batch at index {batch_start}: {e}")
                continue

            if update_mode == 'update' and existing_id_set:
                self.collection.upsert(ids = new_ids,
                                       documents = new_texts,
                                       metadatas = new_metas,
                                       embeddings = new_embeddings)
                stats['updated'] += len(new_ids)
            else:
                self.collection.add(ids = new_ids,
                                    documents = new_texts,
                                    metadatas = new_metas,
                                    embeddings = new_embeddings)
                stats['added'] += len(new_ids)
            
            logger.debug(f"  Wrote batch of {len(new_ids)} documents "
                         f"(mode={update_mode})")
        # For each document:
        #   - Generate document ID
        #   - Check if exists
        #   - Get embedding
        #   - Add or update in collection
        # Return statistics

        return stats
    
    def process_all_text_data(self, base_path: str, update_mode: str = 'skip') -> Dict[str, int]:
        """
        Process all text files and add to ChromaDB
        
        Args:
            base_path: Base directory containing data folders
            update_mode: How to handle existing documents:
                        'skip' - skip existing documents (default)
                        'update' - update existing documents
                        'replace' - delete all existing documents from file and re-add
            
        Returns:
            Statistics about processed files
        """
        stats = {
            'files_processed': 0,
            'documents_added': 0,
            'documents_updated': 0,
            'documents_skipped': 0,
            'errors': 0,
            'total_chunks': 0,
            'missions': {}
        }
        
        # Get files to process
        files = self.scan_text_files_only(base_path)

        # Loop through each file
        for file_path in files:
            try:
                # Process file and add to collection
                logger.info(f"Processing: {file_path.name}")  
                documents = self.process_text_file(file_path)

                if not documents:
                    logger.warning(f"No context extracted from {file_path.name}")
                    continue
                
                result = self.add_documents_to_collection(documents, file_path, update_mode=update_mode)

                # Update statistics
                mission = self.extract_mission_from_path(file_path)
                if mission not in stats['missions']:
                    stats['missions'][mission] = {'files': 0, 'chunks': 0, 'added': 0, 'updated': 0, 'skipped': 0}
                
                stats['missions'][mission]['files'] += 1
                stats['missions'][mission]['chunks'] += len(documents)
                stats['missions'][mission]['added'] += result['added']
                stats['missions'][mission]['updated'] += result['updated']
                stats['missions'][mission]['skipped'] += result['skipped']
                stats['files_processed'] += 1
                stats['total_chunks'] += len(documents)
                stats['documents_added'] += result['added']
                stats['documents_updated'] += result['updated']
                stats['documents_skipped'] += result['skipped']

            except Exception as e:
                # Handle errors gracefully
                logger.error(f"Error processing {file_path}: {e}")
                stats['errors'] += 1
        
        return stats
    
    def get_collection_info(self) -> Dict[str, Any]:
        """Get information about the ChromaDB collection"""
        #  Return collection name, document count, metadata
        return {'collection_name': self.collection.name,
                'document_count': self.collection.count(),
                'metadatas': self.collection.metadata}
        
    
    def query_collection(self, query_text: str, n_results: int = 5) -> Dict[str, Any]:
        """
        Query the collection for testing
        
        Args:
            query_text: Query text
            n_results: Number of results to return
            
        Returns:
            Query results
        """
        # Perform test query and return results

        return self.collection.query(query_text= query_text, n_results=n_results)
        
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get detailed statistics about the collection"""
        try:
            # Get all documents to analyze
            all_docs = self.collection.get()
            
            if not all_docs['metadatas']:
                return {'error': 'No documents in collection'}
            
            stats = {
                'total_documents': len(all_docs['metadatas']),
                'missions': {},
                'data_types': {},
                'document_categories': {},
                'file_types': {}
            }
            
            # Analyze metadata
            for metadata in all_docs['metadatas']:
                mission = metadata.get('mission', 'unknown')
                data_type = metadata.get('data_type', 'unknown')
                doc_category = metadata.get('document_category', 'unknown')
                file_type = metadata.get('file_type', 'unknown')
                
                # Count by mission
                stats['missions'][mission] = stats['missions'].get(mission, 0) + 1
                
                # Count by data type
                stats['data_types'][data_type] = stats['data_types'].get(data_type, 0) + 1
                
                # Count by document category
                stats['document_categories'][doc_category] = stats['document_categories'].get(doc_category, 0) + 1
                
                # Count by file type
                stats['file_types'][file_type] = stats['file_types'].get(file_type, 0) + 1
            
            return stats
            
        except Exception as e:
            logger.error(f"Error getting collection stats: {e}")
            return {'error': str(e)}

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='ChromaDB Embedding Pipeline for NASA Data')
    parser.add_argument('--data-path', default='.', help='Path to data directories')
    parser.add_argument('--openai-key', required=True, help='OpenAI API key')
    parser.add_argument('--chroma-dir', default='./chroma_db_openai', help='ChromaDB persist directory')
    parser.add_argument('--collection-name', default='nasa_space_missions_text', help='Collection name')
    parser.add_argument('--embedding-model', default='text-embedding-3-small', help='OpenAI embedding model')
    parser.add_argument('--chunk-size', type=int, default=500, help='Text chunk size')
    parser.add_argument('--chunk-overlap', type=int, default=100, help='Chunk overlap size')
    parser.add_argument('--batch-size', type=int, default=50, help='Batch size for processing')
    parser.add_argument('--update-mode', choices=['skip', 'update', 'replace'], default='skip',
                       help='How to handle existing documents: skip, update, or replace')
    parser.add_argument('--test-query', help='Test query after processing')
    parser.add_argument('--stats-only', action='store_true', help='Only show collection statistics')
    parser.add_argument('--delete-source', help='Delete all documents from a specific source pattern')
    
    args = parser.parse_args()
    
    # Initialize pipeline
    logger.info("Initializing ChromaDB Embedding Pipeline...")
    pipeline = ChromaEmbeddingPipelineTextOnly(
        openai_api_key=args.openai_key,
        chroma_persist_directory=args.chroma_dir,
        collection_name=args.collection_name,
        embedding_model=args.embedding_model,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap
    )
    
    # Handle delete source operation
    if args.delete_source:
        deleted_count = pipeline.delete_documents_by_source(args.delete_source)
        logger.info(f"Deleted {deleted_count} documents matching source pattern: {args.delete_source}")
        return
    
    # If stats only, show collection statistics and exit
    if args.stats_only:
        logger.info("Collection Statistics:")
        stats = pipeline.get_collection_stats()
        for key, value in stats.items():
            logger.info(f"{key}: {value}")
        return
    
    # Process all data
    logger.info(f"Starting text data processing with update mode: {args.update_mode}")
    start_time = time.time()
    
    stats = pipeline.process_all_text_data(args.data_path, update_mode=args.update_mode)
    
    end_time = time.time()
    processing_time = end_time - start_time
    
    # Print results
    logger.info("=" * 60)
    logger.info("PROCESSING COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Files processed: {stats['files_processed']}")
    logger.info(f"Total chunks created: {stats['total_chunks']}")
    logger.info(f"Documents added to collection: {stats['documents_added']}")
    logger.info(f"Documents updated in collection: {stats['documents_updated']}")
    logger.info(f"Documents skipped (already exist): {stats['documents_skipped']}")
    logger.info(f"Errors: {stats['errors']}")
    logger.info(f"Processing time: {processing_time:.2f} seconds")
    
    # Mission breakdown
    logger.info("\nMission breakdown:")
    for mission, mission_stats in stats['missions'].items():
        logger.info(f"  {mission}: {mission_stats['files']} files, {mission_stats['chunks']} chunks")
        logger.info(f"    Added: {mission_stats['added']}, Updated: {mission_stats['updated']}, Skipped: {mission_stats['skipped']}")
    
    # Collection info
    collection_info = pipeline.get_collection_info()
    logger.info(f"\nCollection: {collection_info.get('collection_name', 'N/A')}")
    logger.info(f"Total documents in collection: {collection_info.get('document_count', 'N/A')}")
    
    # Test query if provided
    if args.test_query:
        logger.info(f"\nTesting query: '{args.test_query}'")
        results = pipeline.query_collection(args.test_query)
        if results and 'documents' in results:
            logger.info(f"Found {len(results['documents'][0])} results:")
            for i, doc in enumerate(results['documents'][0][:3]):  # Show top 3
                logger.info(f"Result {i+1}: {doc[:200]}...")
    
    logger.info("Pipeline completed successfully!")

if __name__ == "__main__":
    main()
