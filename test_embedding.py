#!/usr/bin/env python3
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import box

console = Console()

# Load model
console.print("[cyan]Loading embedding model...[/cyan]")
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
console.print("[green]✓ Model loaded: all-MiniLM-L6-v2[/green]\n")

# Metadata samples
metadata_items = [
    {"id": 1, "category_id": 5, "rating": 4.8, "popularity": 92, "quality": 0.85},
    {"id": 2, "category_id": 3, "rating": 3.2, "popularity": 45, "quality": 0.55},
    {"id": 3, "category_id": 8, "rating": 4.5, "popularity": 78, "quality": 0.80},
    {"id": 4, "category_id": 5, "rating": 4.7, "popularity": 88, "quality": 0.82},
    {"id": 5, "category_id": 2, "rating": 2.1, "popularity": 28, "quality": 0.35},
]

def calculate_quality_score(text: str) -> float:
    """Calculate quality score based on text content."""
    words = text.lower().split()
    word_count = len(words)
    
    keywords = {'python', 'machine', 'learning', 'data', 'model', 'embedding', 
                'database', 'search', 'algorithm', 'network', 'training'}
    tech_terms = {'transformer', 'neural', 'vector', 'similarity', 'accuracy', 
                  'precision', 'recall', 'clustering', 'quality', 'performance'}
    
    length_score = min(word_count / 50, 1.0) * 30
    word_score = min(word_count / 15, 1.0) * 25
    keyword_score = sum(1 for w in words if any(kw in w for kw in keywords)) / 5 * 25
    tech_score = sum(1 for w in words if any(t in w for t in tech_terms)) / 3 * 20
    
    return length_score + word_score + keyword_score + tech_score

# Create embeddings
metadata_strings = [
    "Python machine learning model with high rating and excellent quality",
    "Database system with average popularity and moderate quality metrics",
    "Data analysis algorithm with good relevance score and decent rating",
    "Neural network classifier with high quality and strong optimization",
    "Basic data processing tool with low popularity and poor relevance"
]

embeddings = embedding_model.encode(metadata_strings)
quality_scores = {i+1: calculate_quality_score(s) for i, s in enumerate(metadata_strings)}

# Similarity analysis
similarity_matrix = cosine_similarity(embeddings)

table = Table(title="Similarity Matrix", box=box.ROUNDED)
table.add_column("ID", style="cyan")
for j in range(5):
    table.add_column(f"ID {j+1}", justify="right", style="magenta")

for i, row in enumerate(similarity_matrix):
    table.add_row(f"ID {i+1}", *[f"{s:.3f}" for s in row])

console.print(table)

# Query search
query = "Machine learning model with high quality and strong performance"
query_embedding = embedding_model.encode(query)
similarities = cosine_similarity([query_embedding], embeddings)[0]

console.print(Panel(f"Query: [yellow]{query}[/yellow]", title="Search Query", expand=False))

result_table = Table(title="Top 3 Results", box=box.ROUNDED)
result_table.add_column("Rank", style="cyan")
result_table.add_column("ID", style="green")
result_table.add_column("Similarity", justify="right", style="yellow")
result_table.add_column("Quality", justify="right", style="blue")

for rank, (idx, sim) in enumerate(sorted(enumerate(similarities), key=lambda x: x[1], reverse=True)[:3], 1):
    item = metadata_items[idx]
    result_table.add_row(
        str(rank),
        str(item['id']),
        f"{sim:.4f}",
        f"{quality_scores[item['id']]:.2f}"
    )

console.print(result_table)